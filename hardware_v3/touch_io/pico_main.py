"""MicroPython main.py for a dedicated Pico. Samples only; no drive or command parser."""
import struct
import binascii


def table():
    out=[]
    for i in range(256):
        x=i << 8
        for j in range(8):
            x=((x << 1) ^ (0x1021 if x & 0x8000 else 0)) & 0xffff
        out.append(x)
    return out


CRC=table()
FORMAT="<8sIIHB16H"


def crc16(payload):
    c=0xffff
    for b in payload:
        c=((c << 8) & 0xffff) ^ CRC[(c >> 8) ^ b]
    return c


def level(seq):
    # Alternating low and high nibbles identify each second for 256 s.
    # Distinct pulse-width ranges identify parity. No USB command is required.
    block=seq//50
    high=22+((block//32)&15) if block&1 else 3+((block//2)&15)
    return int(seq%50<high)


def encode(uid,seq,t0,span,flags,off,on):
    p=struct.pack(FORMAT,uid,seq,t0,span,flags,*(off+on))
    return "TC1,"+binascii.hexlify(p+struct.pack("<H",crc16(p))).decode()


class Bank:
    def __init__(self,spi,cs,led,wait_us):
        self.spi=spi
        self.cs=cs
        self.led=led
        self.wait=wait_us
        self.cmd=[bytes((6 | (i >> 2),(i & 3) << 6,0)) for i in range(8)]
        self.buf=bytearray(3)

    def scan(self,state):
        self.led.value(state)
        try:
            self.wait(450)
            out=[]
            for cmd in self.cmd:
                self.cs.value(0)
                try:
                    self.spi.write_readinto(cmd,self.buf)
                finally:
                    self.cs.value(1)
                out.append(((self.buf[1]&15)<<8) | self.buf[2])
            return out
        finally:
            self.led.value(0)


def loop():
    import gc
    import machine
    from machine import Pin,SPI
    from time import ticks_us,ticks_diff,ticks_add,sleep_us
    led=Pin(13,Pin.OUT,value=0)
    sync=Pin(15,Pin.OUT,value=0)
    cs=Pin(17,Pin.OUT,value=1)
    spi=SPI(0,baudrate=500000,polarity=0,phase=0,sck=Pin(18),mosi=Pin(19),miso=Pin(16))
    bank=Bank(spi,cs,led,sleep_us)
    uid=machine.unique_id()
    if len(uid)!=8:
        raise ValueError("expected Raspberry Pi Pico ID")
    seq=0
    stamp=0
    prev=ticks_us()
    due=ticks_add(prev,20000)
    try:
        while True:
            gap=ticks_diff(due,ticks_us())
            if gap>0:
                sleep_us(gap)
            bit=level(seq)
            start=ticks_us()
            sync.value(bit)
            elapsed=ticks_diff(start,prev)
            late=elapsed<=0 or (seq!=0 and not 7000<=elapsed<=14000)
            stamp=(stamp+elapsed)&0xffffffff
            prev=start
            off=bank.scan(0)
            on=bank.scan(1)
            span=ticks_diff(ticks_us(),start)
            if span<0 or span>6000:
                span=65535
                late=True
            print(encode(uid,seq,stamp,span,bit | (2 if late else 0),off,on))
            seq=(seq+1)&0xffffffff
            due=ticks_add(start if late else due,10000)
            if seq%16==0:
                gc.collect()
    finally:
        led.value(0)
        sync.value(0)
        cs.value(1)


if __name__=="__main__":
    loop()
