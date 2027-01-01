// Replay real CPU operands alongside timed, layout-only VM commands. Emit no model data.
#include "kernels.hpp"
#include "device.hpp"
#include <omp.h>
#include <semaphore.h>
#include <sys/resource.h>
#include <thread>
#include <random>
#include <numeric>
#include <map>
#include <fstream>
#include <iomanip>

static std::mt19937 rng(20270101);
static std::vector<std::unique_ptr<Gemv>> cmds;
static Gemv *make_cmd(std::string role,int cols,int rows) {
    cmds.emplace_back(new Gemv(role,cols,rows));
    return cmds.back().get();
}
static Gemv *qkv[5][4],*wo,*gate[8],*down[8];
static std::ofstream logdata;
static void calibrate() {
    for (int g:{1,2,4}) for (int i=0;i<g;i++) {
        int rows=mla ? 3072/g+(i==0?576:0) : 5120/g;
        qkv[g][i]=make_cmd("qkv"+std::to_string(g)+"_"+std::to_string(i),2048,rows);
    }
    wo=make_cmd("wo",mla?2048:4096,2048);
    for (int i=0;i<topk;i++) {
        gate[i]=make_cmd("gate_up",2048,width*2);
        down[i]=make_cmd("down",width,2048);
    }
    std::vector<Gemv *> shapes;
    for (auto &ptr:cmds) {
        for (int i=0;i<3;i++) ptr->run();
        ptr->verify();
        if (ptr->id<=10) shapes.push_back(ptr.get());
    }
    for (int r=0;r<60;r++) {
        std::shuffle(shapes.begin(),shapes.end(),rng);
        for (auto *p:shapes) {
            ns begin=now(); p->run(); ns elapsed=now()-begin;
            auto s=p->verify();
            logdata<<"gemv,"<<r<<','<<p->name<<','<<p->cols<<','<<p->rows<<','<<elapsed
                   <<','<<s.last_delay_ns<<','<<s.last_chip_compute_ns<<','<<s.last_mapped_pages<<'\n';
        }
    }
}
struct Semaphore {
    sem_t s;
    Semaphore() {require(sem_init(&s,0,0)==0,"sem_init");}
    ~Semaphore() {sem_destroy(&s);}
    void post() {require(sem_post(&s)==0,"sem_post");}
    void wait() {while(sem_wait(&s)) require(errno==EINTR,"sem_wait");}
};
// One persistent I/O core. Each response releases just its dependent CPU group.
struct Worker {
    Semaphore start,ready[4];
    int groups=0,cold=0;
    const float *x=nullptr;
    Interval proj[4],gu[8],act[8],dn[8];
    std::thread thread;
    Worker():thread([this] {
        cpu_set_t mask;
        CPU_ZERO(&mask); CPU_SET(11,&mask);
        require(!pthread_setaffinity_np(pthread_self(),sizeof mask,&mask),"producer affinity");
        ready[0].post();
        for (;;) {
            start.wait();
            const int g=groups;
            if (g<0) break;
            if (g) {
                for (int i=0;i<g;i++) {
                    auto &p=*qkv[g][i];
                    memcpy(p.in,x,2048*4);
                    proj[i].start=now(); p.run(); proj[i].end=now();
                    ready[i].post();
                }
            } else {
                for (int i=0;i<cold;i++) {
                    auto &a=*gate[i],&b=*down[i];
                    memcpy(a.in,x,2048*4);
                    gu[i].start=now(); a.run(); gu[i].end=now();
                    act[i].start=now();
                    // Map the simulator's dummy bytes to finite [-4,4) operands.
                    for (int j=0;j<width;j++) {
                        float u=a.out[j]*0x1p-29f,v=a.out[j+width]*0x1p-29f;
                        b.in[j]=(u/(1.f+expf(-u)))*v;
                    }
                    act[i].end=now();
                    dn[i].start=now(); b.run(); dn[i].end=now();
                }
                ready[0].post();
            }
        }
    }) {ready[0].wait();}
    ~Worker(){groups=-1;start.post();thread.join();}
};
static void validate() {
    #pragma omp parallel num_threads(12)
    require(omp_get_num_threads()==12 && omp_get_thread_num()==sched_getcpu(),"unexpected CPU binding");
    float err=0;
    for (auto &s:samples) for (int g:{1,2,4}) for (int i=0;i<g;i++) {
        Heads h(s,weights[s.layer],g,i,12);
        h.run();
        err=std::max(err,h.error(s,i));
    }
    fprintf(stderr,"12-thread reference max abs error %.8g\n",err);
    require(err<=1e-5f,"12-thread attention reference mismatch");
    logdata<<"verify,"<<samples.size()<<','<<err<<'\n';
}
struct Attention {
    Sample &s;
    int g;
    std::vector<std::unique_ptr<Heads>> heads;
    Attention(Sample &s,int g):s(s),g(g) {
        for (int i=0;i<g;i++) {
            heads.emplace_back(new Heads(s,weights[s.layer],g,i,11));
            heads.back()->run();
        }
    }
    void run(Worker &w,int r) {
        w.x=s.x.data(); w.groups=g;
        Interval cpu[4];
        int offset=0;
        ns t=now();
        w.start.post();
        for (int i=0;i<g;i++) {
            w.ready[i].wait();
            cpu[i].start=now();
            auto &h=*heads[i];
            // The command models transfer/computation. The graph uses the paired
            // native projected operands because the device returns dummy bytes.
            h.run();
            int n=ggml_nelements(h.out);
            memcpy(wo->in+offset,h.out->data,4*n);
            offset+=n;
            cpu[i].end=now();
        }
        wo->run();
        ns end=now();
        require(offset==wo->cols,"bad concatenation");
        float err=0;
        for (int i=0;i<g;i++) err=std::max(err,heads[i]->error(s,i));
        if (r<0) return;
        logdata<<"attn,"<<r<<','<<s.padded<<','<<s.layer<<','<<g<<','<<end-t<<','<<err;
        for (int i=0;i<g;i++)
            logdata<<','<<w.proj[i].start-t<<','<<w.proj[i].end-t<<','<<cpu[i].start-t<<','<<cpu[i].end-t;
        logdata<<'\n';
    }
};
static void attention(Worker &w) {
    std::vector<std::unique_ptr<Attention>> sets[5];
    for (int g:{1,2,4}) for (auto &s:samples) {
        sets[g].emplace_back(new Attention(s,g));
        sets[g].back()->run(w,-1);
    }
    std::array<int,3> order{1,2,4};
    int r=0;
    do {
        for (int g:order) {
            auto &v=sets[g];
            std::shuffle(v.begin(),v.end(),rng);
            for (auto &p:v) p->run(w,r);
        }
        ++r;
    } while (std::next_permutation(order.begin(),order.end()));
}
struct FFN {
    Sample &s;
    int hot;
    Experts cpu;
    FFN(Sample &s,int h):s(s),hot(h),cpu(s,weights[s.layer],h,11) {}
    void run(Worker &w,int r,int mode) {
        w.x=s.x.data(); w.groups=0;
        w.cold=mode==0 ? 0 : topk-hot;
        bool host=mode!=1 && cpu.out;
        Interval h;
        ns t=now();
        if (w.cold) w.start.post();
        if (host) {h.start=now();cpu.run();h.end=now();}
        if (w.cold) w.ready[0].wait();
        ns end=(w.cold||host) ? now() : t;
        if (r<0) return;
        ns dev=0,act=0,overlap=0,chain=0;
        for (int i=0;i<w.cold;i++) {
            dev+=w.gu[i].length()+w.dn[i].length();
            act+=w.act[i].length();
            overlap+=h.overlap(w.gu[i])+h.overlap(w.dn[i]);
            chain=w.dn[i].end-t;
        }
        logdata<<"ffn,"<<r<<','<<s.layer<<','<<hot<<','<<mode<<','<<end-t<<','<<h.length()
               <<','<<dev<<','<<act<<','<<overlap<<','<<chain<<'\n';
    }
};
static void feedforward(Worker &w) {
    std::vector<std::unique_ptr<FFN>> sets;
    for (auto &s:samples) if (s.step==128 && (!mla || s.layer))
        for (int h=0;h<=topk;h++) {
            sets.emplace_back(new FFN(s,h));
            sets.back()->run(w,-1,2);
        }
    std::array<int,3> order{0,1,2};
    int r=0;
    do {
        for (int mode:order) {
            std::shuffle(sets.begin(),sets.end(),rng);
            for (auto &p:sets) p->run(w,r,mode);
        }
        ++r;
    } while (std::next_permutation(order.begin(),order.end()));
}
int main(int argc,char **argv) try {
    require(argc==3,"bench INPUT OUTPUT");
    load_model(argv[1]);
    fd=open("/dev/nvme0n1",O_RDWR);
    nsid=ioctl(fd,NVME_IOCTL_ID);
    require(fd>=0 && nsid>0 && !stats().gemv_count,"expected fresh guest device");
    logdata.exceptions(std::ios::badbit|std::ios::failbit);
    logdata.open(argv[2]);
    validate();
    rusage before{},after{};
    getrusage(RUSAGE_SELF,&before);
    calibrate();
    {
        Worker w;
        attention(w);
        feedforward(w);
    }
    getrusage(RUSAGE_SELF,&after);
    auto st=stats();
    require(st.gemv_count==issued && st.layout_hit_count==issued && !st.layout_miss_count &&
            after.ru_majflt==before.ru_majflt,"incomplete commands or disk fault");
    logdata<<"stats,"<<st.config_cr_read_ns<<','<<st.gemv_count<<','<<st.layout_hit_count<<','
           <<st.layout_miss_count<<','<<after.ru_majflt-before.ru_majflt<<'\n';
    logdata.close();
    fprintf(stderr,"completed %lu commands\n",issued.load());
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr,"FAILED: %s\n",e.what());
    return 1;
}
