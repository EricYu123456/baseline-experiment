"""Timing model for matrix-vector products inside an AiF SSD (Lee et al., ISCA 2025).

Geometry and rates follow the paper: 8 channels x 2 chips x 4 planes, 16 KiB pages,
2 GB/s per flash channel, 8 GB/s PCIe. Times are in microseconds unless a name says ms.
"""
from dataclasses import dataclass

CHANNELS, CHIPS_PER_CHANNEL, PLANES_PER_CHIP = 8, 2, 4
CHIPS = CHANNELS * CHIPS_PER_CHANNEL
PLANES = CHIPS * PLANES_PER_CHIP
PAGE = 16 * 1024
CHANNEL_GBS, PCIE_GBS = 2.0, 8.0
Q8 = 34 / 32            # bytes per weight in llama.cpp Q8_0
HANDOFF_US = 50.0       # our assumption: flash result ready -> host threads start


@dataclass(frozen=True)
class Flash:
    first_us: float     # first page of a run on every plane
    next_us: float      # each following page
    chip_gbs: float     # in-chip ECC / MAC rate

    def read_us(self, pages):
        """Pages are striped over all planes; the busiest plane or chip sets the time."""
        waves, per_chip = ceil_div(pages, PLANES), ceil_div(pages, CHIPS)
        return max(self.first_us + (waves - 1) * self.next_us, per_chip * PAGE / self.chip_gbs / 1e3)


AIF = Flash(28.0, 9.7, 6.4)                 # cr-read + be-enc
AIF_MINUS = Flash(40.0, 40.0, 1.6)          # ordinary TLC reads (37/46/37 us, mean 40)
AIF_MINUS_ECC = Flash(55.5, 55.5, 1.6)      # the same plus 15.5 us of ECC per read


def ceil_div(a, b):
    return -(-a // b)


def chip_pages(pages):
    """Pages per chip: striped over four partitions, then over the four chips of each."""
    out = []
    for part in range(4):
        n = max(0, ceil_div(pages - part, 4))
        out += [n // 4 + (chip < n % 4) for chip in range(4)]
    return out


def chip_us(pages, flash, tlc=(37.0, 37.0, 46.0)):
    """Read-and-compute time of one chip. Ordinary reads cycle through the three TLC page types."""
    rounds = ceil_div(pages, PLANES_PER_CHIP)
    if flash is AIF:
        blocks = ceil_div(rounds, 176)      # a run ends at the block boundary
        sense = rounds * flash.next_us + blocks * (flash.first_us - flash.next_us)
    else:
        sense = sum(tlc[i % len(tlc)] for i in range(rounds)) + rounds * (flash.next_us - 40.0)
    return max(sense, pages * PAGE / flash.chip_gbs / 1e3)


def command_us(cols, rows, flash, overhead_us, *, tlc=(37.0, 37.0, 46.0)):
    """One matrix-vector command: send the input vector, read and compute, return the output vector."""
    if rows < 1 or cols < 1:
        return 0.0
    pages = chip_pages(ceil_div(int(cols * rows * Q8), PAGE))
    send, last = 4 * cols / CHANNEL_GBS / 1e3, 0.0
    for first in range(0, CHIPS, CHIPS_PER_CHANNEL):
        bus, results = 0.0, []
        for chip in range(first, first + CHIPS_PER_CHANNEL):
            n = rows // CHIPS + (chip < rows % CHIPS)
            if pages[chip] and n:
                bus += send
                results.append((bus + chip_us(pages[chip], flash, tlc), 4 * n / CHANNEL_GBS / 1e3))
        for ready, drain in sorted(results):
            bus = max(bus, ready) + drain
        last = max(last, bus)
    return 4 * (cols + rows) / PCIE_GBS / 1e3 + last + overhead_us


def grouped_attention_schedule(qkv_us, attention_us, handoff_us=HANDOFF_US):
    """Return wall time and QKV overlap with Host handoffs and computation, respectively."""
    flash_end = sum(qkv_us)  # consecutive Flash commands, including their transfers
    per_group = attention_us / len(qkv_us)
    ready = done = wait_overlap = compute_overlap = 0.0
    for t in qkv_us:
        ready += t
        start = max(done, ready)
        wait_overlap += min(handoff_us, max(0.0, flash_end - start))
        start += handoff_us
        compute_overlap += min(per_group, max(0.0, flash_end - start))
        done = start + per_group
    return done, wait_overlap, compute_overlap


def grouped_attention_us(qkv_us, attention_us, handoff_us=HANDOFF_US):
    return grouped_attention_schedule(qkv_us, attention_us, handoff_us)[0]
