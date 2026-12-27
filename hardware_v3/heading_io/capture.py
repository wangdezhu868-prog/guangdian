"""Optional Pi logger for an isolated, external LSM6DSOX only. No chassis writes."""
from __future__ import annotations
from pathlib import Path
import argparse,json,struct,time
from hardware_v3.stop.log import boot_id,ns,check,CLOCK

ADDRESS=0x6A
SENSITIVITY_DPS=.00875
SENSOR="Adafruit4438-LSM6DSOX-Zup-104Hz-250dps"
ODR=(0x10,0x11)


class Board:
    """ST DS12814 rev 4 sections 9.14–9.17 and 9.29 onwards. Dedicated, fresh IMU."""
    def __init__(self,bus,clock=ns):
        self.bus=bus
        self.now=clock
        self.active=False

    def read(self,address):
        return self.bus.read_byte_data(ADDRESS,address)

    def write(self,address,value):
        self.bus.write_byte_data(ADDRESS,address,value)

    def __enter__(self):
        check(self.read(0x0F)==0x6C,"WHO_AM_I is not 0x6c")
        # Identity alone cannot distinguish every related chip. Also inspect the PCB.
        self.ctrl3=self.read(0x12)
        check(self.ctrl3==4 and all(self.read(k)==0 for k in ODR),
              "expect fresh, idle and exclusive IMU, not an in-use bus client")
        try:
            self.write(0x12,0x44)   # block update, increment
            for key in ODR:self.write(key,0x40)  # both at 104 Hz, +/- 2 g and +/- 250 dps
            check([self.read(i) for i in (0x10,0x11,0x12)]==[0x40,0x40,0x44],"readback failed")
            self.active=True
        except BaseException:
            self.stop()
            raise
        return self

    def stop(self):
        self.active=False
        for k in ODR:self.write(k,0)
        self.write(0x12,self.ctrl3)

    def __exit__(self,*_):
        self.stop()

    def sample(self):
        check(self.active,"IMU inactive")
        begin=self.now()
        flag=self.read(0x1e)
        if flag&3!=3:return None
        v=self.bus.read_i2c_block_data(ADDRESS,0x22,12)
        ready=self.now()
        check(len(v)==12 and begin<=ready,"I2C read failed")
        raw=struct.unpack("<6h",bytes(v))
        return dict(kind="imu",read_ns=begin,ready_ns=ready,gyro=list(raw[:3]),accel=list(raw[3:]))


def line(fp,obj):
    fp.write(json.dumps(obj,separators=(",",":"),allow_nan=False)+"\n")


def record(bus,path,run_id,device_id,seconds):
    check(run_id.strip() and device_id.strip() and 2<=seconds<=600,"run ID, device ID and duration")
    with Path(path).open("x",encoding="utf8") as f:
        line(f,dict(schema=1,kind="header",clock=CLOCK,boot=boot_id(),source="pi",run_id=run_id,
                    sensor=SENSOR,device_id=device_id,scale_dps=SENSITIVITY_DPS))
        with Board(bus) as sensor:
            # Discard unsettled samples and drain both banks before recording.
            end=ns()+500_000_000
            while ns()<end:
                sensor.sample()
                time.sleep(.001)
            start=ns()
            end=start+int(seconds*1e9)
            count=0
            while ns()<end:
                r=sensor.sample()
                if r is not None:
                    line(f,r)
                    count+=1
                time.sleep(.001)
        check(count>0,"no complete gyro/accelerometer samples")
        line(f,dict(kind="end",events=count,clean=True))
    return count


def main():
    p=argparse.ArgumentParser()
    for k in ("out","run-id","device-id"):p.add_argument("--"+k,required=True)
    p.add_argument("--seconds",type=float,default=45.)
    p.add_argument("--pi-isolated-4438",action="store_true")
    a=p.parse_args()
    if not a.pi_isolated_4438:p.error("explicit opt-in required for dedicated, verified Adafruit #4438 on I2C1")
    from smbus2 import SMBus
    with SMBus(1) as bus:
        print(record(bus,a.out,a.run_id,a.device_id,a.seconds))


if __name__=="__main__":main()
