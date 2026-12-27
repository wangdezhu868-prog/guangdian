#include <assert.h>
#include <stdio.h>
#include "d_watchdog.h"
int main(void) {
    GD_Drive d={0};
    uint8_t zero[]={0x7b,0,0,0,0,0,0,0,0,0x7b,0x7d};
    uint8_t move[]={0x7b,0,0,0,100,255,156,0,0,0x7c,0x7d};
    assert(!gd_tick(&d,0,1,1));
    assert(!gd_rx(&d,move,11,1));
    assert(gd_rx(&d,zero,11,5));
    assert(!gd_tick(&d,6,1,0));
    assert(gd_tick(&d,7,1,1));
    assert(gd_rx(&d,move,11,8) && d.x==100 && d.y==-100);
    assert(gd_tick(&d,127,1,0));
    move[9]^=1;
    assert(!gd_rx(&d,move,11,127));
    assert(!gd_tick(&d,128,1,0) && d.x==0);
    move[9]^=1;
    assert(!gd_rx(&d,move,11,129));
    assert(gd_rx(&d,zero,11,130));
    assert(gd_tick(&d,131,1,1));
    assert(!gd_tick(&d,132,0,0));
    assert(!gd_tick(&d,133,1,1));
    assert(gd_rx(&d,zero,11,UINT32_MAX-50));
    assert(gd_tick(&d,UINT32_MAX-10,1,1));
    assert(gd_tick(&d,68,1,0));
    assert(!gd_tick(&d,69,1,0));
    puts("D watchdog bench tests passed");
    return 0;
}
