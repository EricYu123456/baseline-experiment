// Userspace client for the pinned NVMeVirt-AiF ABI. Only run inside the disposable guest.
#pragma once
#include "aif.h"
#include <atomic>
#include <fcntl.h>
#include <linux/nvme_ioctl.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include <time.h>
#include <string>
using ns = int64_t;
static ns now() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW,&ts);
    return ns(ts.tv_sec)*1000000000+ts.tv_nsec;
}
static int fd, nsid, next_id;
static std::atomic<uint64_t> issued;
static void submit(uint8_t op,void *ptr,size_t size) {
    nvme_passthru_cmd64 cmd{};
    cmd.opcode=op; cmd.nsid=nsid; cmd.addr=uintptr_t(ptr); cmd.data_len=size;
    cmd.timeout_ms=30000;
    int status=ioctl(fd,NVME_IOCTL_IO64_CMD,&cmd);
    if (status!=0) {
        fprintf(stderr,"ioctl %02x status=%d errno=%d\n",op,status,errno);
        std::abort();
    }
}
static aif_stats_resp stats() {
    alignas(4096) aif_stats_resp s{};
    submit(AIF_OP_STATS,&s,sizeof s);
    require(s.magic==AIF_MAGIC && s.version==AIF_VERSION && s.config_channels==8 &&
            s.config_chips==16 && s.config_planes_per_chip==4 && s.config_page_size==16384 &&
            s.config_pcie_bytes_per_sec==8000000000 && s.config_onfi_bytes_per_sec==2000000000 &&
            s.config_chip_bytes_per_sec==(s.config_cr_read_ns ? 6400000000 : 1600000000) &&
            (!s.config_cr_read_ns || s.config_cr_read_ns==9700),"wrong device configuration");
    return s;
}
struct Interval {
    ns start=0,end=0;
    ns length() const {return end-start;}
    ns overlap(Interval other) const {
        return std::max<ns>(0,std::min(end,other.end)-std::max(start,other.start));
    }
};
struct Gemv {
    int id=++next_id, cols,rows;
    std::string name;
    Byte *buf;
    size_t size;
    float *in;
    int32_t *out;
    Gemv(std::string role,int c,int r):cols(c),rows(r),name(role) {
        alignas(4096) aif_post_req post{};
        post.magic=AIF_MAGIC; post.version=AIF_VERSION; post.flags=AIF_POST_F_LAYOUT_ONLY;
        post.tensor_id=id; post.lba_start=32768+65536*id;
        post.rows=rows; post.cols=cols; post.ggml_type=8; post.elem_size=1;
        post.row_stride=q8(cols,1); post.matrix_nbytes=q8(cols,rows);
        post.lba_count=(post.matrix_nbytes+511)/512;
        snprintf(post.tensor_name,sizeof post.tensor_name,"%s.%d",name.c_str(),id);
        submit(AIF_OP_POST,&post,sizeof post);
        size=sizeof(aif_gemv_req)+4*(cols+rows);
        require(posix_memalign((void**)&buf,4096,size)==0,"memalign");
        memset(buf,0,size);
        auto &r0=*(aif_gemv_req*)buf;
        r0.magic=AIF_MAGIC; r0.version=AIF_VERSION;
        r0.flags=AIF_GEMV_F_DUMMY_OUTPUT|AIF_GEMV_F_CHECK_INPUT;
        r0.tensor_id=id; r0.ggml_type=8;
        r0.lba_start=post.lba_start; r0.lba_count=post.lba_count;
        r0.input_dim=cols; r0.output_dim=rows;
        r0.input_offset=sizeof r0; r0.input_nbytes=4*cols;
        r0.output_offset=sizeof r0+4*cols; r0.output_nbytes=4*rows;
        in=(float*)(buf+r0.input_offset); out=(int32_t*)(buf+r0.output_offset);
        for (int j=0;j<cols;j++) in[j]=float((j+id)%17)/17.f;
    }
    ~Gemv(){free(buf);}
    Gemv(const Gemv &)=delete;
    void run() {
        submit(AIF_OP_GEMV,buf,size);
        ++issued;
    }
    aif_stats_resp verify() {
        auto s=stats();
        uint64_t sum=0;
        for (int j=0;j<4*cols;j++) sum=sum*131+((Byte*)in)[j];
        require(s.last_tensor_id==uint64_t(id) && s.last_input_checksum==sum &&
                s.last_matrix_nbytes==q8(cols,rows) && s.last_active_chips==16 &&
                !s.layout_miss_count && s.last_delay_ns>0,"GEMV stats mismatch");
        for (int j=0;j<4*rows;j++)
            require(((Byte*)out)[j]==Byte(j+id+sum),"GEMV response mismatch");
        return s;
    }
};
