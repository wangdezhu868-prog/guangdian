"""Single guarded entry for my local tests on the Windows laptop."""
import os, sys, msvcrt, ctypes as c, pathlib, runpy, threading, time
from ctypes.wintypes import DWORD, HANDLE
home = pathlib.Path.home()
lockfile = (home/'.codex-shared-cpu.lock').open('a+b')
lockfile.seek(0)
msvcrt.locking(lockfile.fileno(),msvcrt.LK_NBLCK,1)
for name in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMEXPR_MAX_THREADS','OPENCV_FOR_THREADS_NUM','VECLIB_MAXIMUM_THREADS','TORCH_NUM_THREADS']:
    os.environ[name]='1'
os.environ["PYTHONUTF8"]="1"
k=c.WinDLL("kernel32",use_last_error=True)
k.CreateJobObjectW.restype=HANDLE
job=HANDLE(k.CreateJobObjectW(None,None))
proc=HANDLE(-1)
class INFO(c.Structure):
    _fields_=[('time',c.c_longlong*2),('flags',DWORD),('min',c.c_size_t),('max',c.c_size_t),('active',DWORD),('aff',c.c_size_t),('pri',DWORD),('sched',DWORD),('io',c.c_uint64*6),('psize',c.c_size_t),('jsize',c.c_size_t),('peakp',c.c_size_t),('peakj',c.c_size_t)]
a=INFO(flags=0x10|0x8|0x20|0x200, active=6, aff=1<<14, pri=0x4000, jsize=6400*1024**2)
def check(x):
    if not x:raise c.WinError(c.get_last_error())
check(k.SetInformationJobObject(job,9,c.byref(a),c.sizeof(a)))
check(k.AssignProcessToJobObject(job,proc))
check(k.SetProcessAffinityMask(proc,1<<14))
check(k.SetPriorityClass(proc,0x4000))
def timer():
    time.sleep(1200)
    k.TerminateJobObject(job,125)
threading.Thread(target=timer,daemon=True).start()
sys.path[0]=str(pathlib.Path.cwd())
if sys.argv[1]=='gpu':
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>3*1024**3
    torch.cuda.set_per_process_memory_fraction(.42)
    print(torch.cuda.get_device_name(),torch.cuda.mem_get_info(),flush=True)
sys.argv=sys.argv[2:]
runpy.run_module(sys.argv[0],run_name='__main__',alter_sys=True)
