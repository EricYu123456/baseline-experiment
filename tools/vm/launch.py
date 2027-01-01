"""Boot one isolated KVM guest from the working directory. Never attach a physical drive."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time


def execute(stream, name):
    stream.write(json.dumps({"execute": name}).encode() + b"\n")
    while True:
        event = json.loads(stream.readline())
        if "return" in event:
            return event["return"]
        if "error" in event:
            raise RuntimeError(event)


def pin(vm, path):
    with socket.socket(socket.AF_UNIX) as s:
        for _ in range(300):
            if vm.poll() is not None:
                raise RuntimeError("guest stopped before start")
            try:
                s.connect(path)
                break
            except (FileNotFoundError, ConnectionRefusedError):
                time.sleep(.05)
        else:
            raise TimeoutError("missing QMP socket")
        s.settimeout(10)
        with s.makefile("rwb", buffering=0) as st:
            if "QMP" not in json.loads(st.readline()):
                raise ValueError("bad QMP greeting")
            execute(st, "qmp_capabilities")
            vcpus = execute(st, "query-cpus-fast")
            if sorted(c["cpu-index"] for c in vcpus) != list(range(16)):
                raise ValueError("unexpected vCPU topology")
            for c in vcpus:
                tid = c["thread-id"]
                cores = {40 + c["cpu-index"]}
                os.sched_setaffinity(tid, cores)
                if os.sched_getaffinity(tid) != cores:
                    raise ValueError("failed to pin vCPU")
            execute(st, "cont")


def run(kernel, model, profile):
    if model not in ("deepseek", "qwen3") or profile not in ("minus", "full"):
        raise ValueError("unsupported configuration")
    stem = f"{model}_{profile}"
    disk = Path(model + ".img")
    if not disk.is_file() or disk.is_symlink():
        raise ValueError("missing local input image")
    with tempfile.TemporaryDirectory(dir=".") as tmp:
        out = Path(tmp) / "timing.raw"
        with out.open("xb") as f:
            f.truncate(16 << 20)
        qmp = f"{tmp}/control"
        args = ["taskset", "-c", "56", "qemu-system-x86_64", "-enable-kvm", "-cpu", "host",
                "-m", "36G", "-smp", "16", "-kernel", kernel, "-initrd", "guest.cpio.gz",
                "-append", "console=ttyS0 rdinit=/init memmap=24G$12G isolcpus=13,14 panic=-1 pci=conf1",
                "-no-reboot", "-display", "none", "-monitor", "none", "-serial", "stdio", "-net", "none",
                "-drive", f"file={disk},format=raw,if=virtio,readonly=on",
                "-drive", f"file={out},format=raw,if=virtio",
                "-S", "-qmp", f"unix:{qmp},server=on,wait=off"]
        log = Path(stem + ".log")
        with log.open("wb") as f, subprocess.Popen(args, stdout=f, stderr=subprocess.STDOUT) as vm:
            try:
                pin(vm, qmp)
                vm.wait(timeout=300)
            finally:
                if vm.poll() is None:
                    vm.kill()
        trace = out.read_bytes().split(b"\0", 1)[0]
        expected = b"stats,0," if profile == "minus" else b"stats,9700,"
        if (vm.returncode or b"AIF_VM_DONE" not in log.read_bytes() or
                not trace or not trace.splitlines()[-1].startswith(expected)):
            raise RuntimeError(f"guest failed, see {log}")
        Path(stem + ".csv").write_bytes(trace)
        print(stem, trace.splitlines()[-1].decode(), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
