"""Build the actual q4lite tile with its source codecs. No model or server needed."""
import argparse
from pathlib import Path
import subprocess
import tempfile


def between(src, start, end):
    lo = src.index(start)
    return src[lo:src.index(end, lo)] + "\n"


def unit(engine):
    q = engine / "src/q4lite"
    ling = engine / "src/ling32"
    types = (ling / "ling32_kernels.hpp").read_text()
    dev = (ling / "ling32_dev.cuh").read_text()
    codec = (q / "q4_codec.hpp").read_text()
    m = (q / "q4_moe.cu").read_text()
    return "".join([
        between(m, "constexpr int kGNT =", "// ---"),
        between(types, "struct ExpertDesc {", "}  // namespace"),
        between(types, "struct Q8Blk {", "static_assert(sizeof(Q8Blk)"),
        between(codec, "Q4_HD constexpr int sb_bytes", "constexpr float kNorm128").replace("Q4_HD", "__device__"),
        "namespace dk {\n",
        between(dev, "template <int CODE>\n__device__ __forceinline__ void load_w8", "\n}\n"), "}\n}\n",
        between(m, "__device__ __forceinline__ int q4_dp4a", "__device__ __forceinline__ float warp_sum"),
        between(m, "__device__ __forceinline__ uint32_t ld16", "// ---"),
        between(m, "__constant__ uint32_t c_e8p_tab", "// the host's choice"),
        between(m, "template <int C, int L = 0>\n__device__ __forceinline__ void fill_tab", "template <int C>\n__device__ __forceinline__ uint32_t qprep"),
        (q / "q4_pascal_mmq.cuh").read_text(),
    ])


def run(cuda=False, sanitize=False):
    here = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "kernel.inc").write_text(unit(here.parent.parent))
        source = here / "pascal_mmq_host.cpp"
        exe = str(work / "mmq")
        flags = (["nvcc", "-x", "cu", "-arch=sm_61", "-std=c++17", "-Xptxas=-v"]
                 if cuda else ["g++", "-std=c++20", "-pthread", "-fno-strict-aliasing"])
        subprocess.run([*flags, "-O2", "-I", tmp, str(source), "-o", exe], check=True)
        cmd = ["compute-sanitizer", "--error-exitcode", "1", exe] if sanitize else [exe]
        subprocess.run(cmd, check=True, timeout=180)


def test_host():
    run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--sanitize", action="store_true")
    args = parser.parse_args()
    run(args.cuda or args.sanitize, args.sanitize)
