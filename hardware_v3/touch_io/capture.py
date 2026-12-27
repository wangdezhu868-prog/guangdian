"""Read-only acquisition. Call from Pi OS on an isolated bench or replay stored logs."""
from __future__ import annotations
import argparse
from contextlib import contextmanager
from pathlib import Path
import os
import select
import time
from .reader import Reader,CHANNELS,require
from .calibrate import read,save


def now():
    return time.clock_gettime_ns(time.CLOCK_BOOTTIME)


def clock_offset():
    candidates=[]
    for _ in range(8):
        lo=now()
        mono=time.monotonic_ns()
        hi=now()
        candidates.append((hi-lo,(lo+hi)//2-mono))
    spread,value=min(candidates)
    require(spread<250_000,"clock_bridge")
    return value


@contextmanager
def passive(device,chip,sync_line,foil_line=None):
    """Yield read(timeout_seconds). Request GPIO inputs only and open USB O_RDONLY.

    The caller must close the context on failure and invalidate the Reader.
    """
    import tty
    import termios
    import gpiod
    from gpiod.line import Direction,Edge,Clock
    offset=clock_offset()
    lines=[sync_line] if foil_line is None else [sync_line,foil_line]
    require(len(set(lines))==len(lines) and all(x>=0 for x in lines),"gpio_offsets")
    cfg=gpiod.LineSettings(direction=Direction.INPUT,edge_detection=Edge.BOTH,event_clock=Clock.MONOTONIC)
    with gpiod.request_lines(str(chip),consumer="M294 touch audit",config={tuple(lines):cfg}) as gpio:
        fd=os.open(device,os.O_RDONLY|os.O_NONBLOCK|os.O_NOCTTY)
        try:
            original=termios.tcgetattr(fd)
            tty.setraw(fd)
            termios.tcflush(fd,termios.TCIFLUSH)
            buf=bytearray()
            serial_seq=None
            def poll(timeout=.01):
                nonlocal serial_seq
                out=[]
                waiting,_,_=select.select([fd,gpio.fd],[],[],timeout)
                if gpio.fd in waiting or gpio.wait_edge_events(timeout=0.):
                    for event in gpio.read_edge_events():
                        if serial_seq is not None:
                            require(event.global_seqno==serial_seq+1,"gpio_queue_lost")
                        serial_seq=event.global_seqno
                        stamp=event.timestamp_ns+offset
                        require(-250_000<=now()-stamp<=40_000_000,"late_gpio")
                        out.append(dict(kind="sync" if event.line_offset==sync_line else "foil",
                                   ns=stamp,level=int(event.event_type==gpiod.EdgeEvent.Type.RISING_EDGE)))
                if fd in waiting:
                    chars=os.read(fd,4096)
                    t=now()
                    require(chars and abs(clock_offset()-offset)<500_000,"disconnect_or_suspend")
                    buf.extend(chars)
                    while b"\n" in buf:
                        end=buf.index(10)
                        line=bytes(buf[:end]).rstrip(b"\r").decode("ascii","replace")
                        del buf[:end+1]
                        out.append(dict(kind="packet",ns=t,line=line))
                    require(len(buf)<256,"serial_framing")
                return out
            try: yield poll
            finally: termios.tcsetattr(fd,termios.TCSANOW,original)
        finally: os.close(fd)


def feed(reader,event):
    if event["kind"]=="sync": reader.edge(event["ns"],event["level"])
    elif event["kind"]=="packet":
        reader.ingest(event["line"],event["ns"])
        return reader.snapshot(event["ns"])
    return None


def schedule(start_ns,mode,seconds):
    windows=[]
    prompts=[]
    if mode in ("fit","single"):
        t=start_ns
        for name in (["idle",*CHANNELS,"return_idle"] if mode=="fit" else ["idle","selected","return_idle"]):
            prompts.append((t,"RELEASE ALL" if "idle" in name else "HOLD ONLY "+name))
            windows.append(dict(phase=name,start_ns=t+4_000_000_000,end_ns=t+5_500_000_000))
            t+=5_600_000_000
        return t+100_000_000,windows,prompts
    require(.95<=seconds<=240,"duration")
    prompts=[(start_ns,"BEGIN, hold released for 0.5s first and last")]
    return start_ns+round(seconds*1e9),windows,prompts


def record(a):
    require(a.pi and a.motor_power_isolated and not a.out.exists() and a.setup.strip(),"bench_only")
    require(not a.stationary or a.mode=="single","stationary_only_for_single")
    if a.mode=="latency":
        require(a.channel is not None and 0<=a.channel<8 and a.foil_line is not None,"channel_and_foil")
    if a.mode in ("fit","single"): require(a.foil_line is None,"remove_foil")
    if a.mode=="single": require(a.channel in range(8),"single_channel_index")
    events=[]
    with passive(a.device,a.chip,a.sync_line,a.foil_line) as poll:
        start=now()+2_000_000_000
        end,windows,prompts=schedule(start,a.mode,a.seconds)
        if a.stationary: prompts=[(stamp,"LEAVE FIXTURE UNTOUCHED") for stamp,_ in prompts]
        print("ARMING LOGGER ONLY",CHANNELS[a.channel] if a.channel is not None else "",flush=True)
        while now()<=end+100_000_000:
            if prompts and now()>=prompts[0][0]:
                print(prompts.pop(0)[1],flush=True)
            events.extend(poll(.008))
    log=dict(schema=1,clock="CLOCK_BOOTTIME",source="pi",setup=a.setup,mode=a.mode,
             start_ns=start,end_ns=end,windows=windows,channel=a.channel,events=events,
             complete=True,sync_offset=a.sync_line,foil_offset=a.foil_line,stationary=a.stationary)
    save(a.out,log)
    print("RELEASE, recorded events",len(events))
    if a.mode=="single":
        from .calibrate import single
        print(single(log))


def replay(log,cfg):
    require(log["setup"]==cfg["setup"] and log["complete"] is True and log["clock"]=="CLOCK_BOOTTIME",
            "wrong_session")
    reader=Reader(cfg,source=log["source"])
    results=[]
    for event in log["events"]:
        item=feed(reader,event)
        if item is not None and log["start_ns"]<=event["ns"]<=log["end_ns"]:
            results.append(item)
    require(results,"no_frames")
    return dict(source=log["source"],setup=log["setup"],frames=len(results),
                valid=sum(r["valid"] for r in results),observations=results)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["fit","single","latency","observe","replay"])
    p.add_argument("--pi",action="store_true")
    p.add_argument("--motor-power-isolated",action="store_true")
    p.add_argument("--stationary",action="store_true",help="pre-mounted tilt fixture, no hand pressure")
    p.add_argument("--setup",default="")
    p.add_argument("--device",type=Path)
    p.add_argument("--chip",type=Path)
    p.add_argument("--sync-line",type=int)
    p.add_argument("--foil-line",type=int)
    p.add_argument("--channel",type=int)
    p.add_argument("--seconds",type=float,default=12.)
    p.add_argument("--input",type=Path)
    p.add_argument("--profile",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.mode=="replay":
        if not a.input or not a.profile:p.error("need --input and --profile")
        save(a.out,replay(read(a.input),read(a.profile)))
    else:
        if not a.device or not a.chip or a.sync_line is None:p.error("specify device, gpiochip and sync offset")
        record(a)
