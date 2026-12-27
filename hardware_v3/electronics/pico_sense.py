"""Optional MicroPython RP2040 worker for URM09 V1.0 only. No motor or laser drive.
USB stdout sends one JSON line per completed probe. Sensor timestamps wrap;
synchronise the host clock separately, never treat receive time as capture.
"""
from machine import Pin, I2C, ADC
from time import ticks_ms, ticks_diff, sleep_ms
import json

mux=0x70
sonar=0x11
bus=I2C(0,sda=Pin(4),scl=Pin(5),freq=100000)
light=ADC(26)

def route(i):
    bus.writeto(mux,bytes([1<<i]))

def init(i):
    route(i)
    ident=bus.readfrom_mem(sonar,1,2)
    if ident!=bytes([1,0x10]):
        raise ValueError("SEN0304 firmware mismatch")
    bus.writeto_mem(sonar,7,bytes([0x20]))  # passive, 500 cm range
    if bus.readfrom_mem(sonar,7,1)!=bytes([0x20]):
        raise ValueError("passive mode not verified")

def loop():
    for i in range(4): init(i)
    seq=0
    while True:
        i=seq%4
        ts=ticks_ms()
        cm=None
        err=None
        try:
            route(i)
            ts=ticks_ms()
            bus.writeto_mem(sonar,8,bytes([1]))
            sleep_ms(50)  # V1.0 specifies approx. 40 ms at 500 cm
            b=bus.readfrom_mem(sonar,3,2)
            raw=b[0]*256+b[1]
            if 2<=raw<=500:
                cm=raw
            else:
                err="out_of_range"
        except OSError:
            err="i2c_fault"
        dt=ticks_diff(ticks_ms(),ts)
        if dt<50: sleep_ms(50-dt)
        print(json.dumps(dict(seq=seq,face=i,tx_tick_ms=ts,age_ms=ticks_diff(ticks_ms(),ts),
                              cm=cm,light_u16=light.read_u16(),err=err)))
        seq+=1

if __name__=="__main__":
    loop()
