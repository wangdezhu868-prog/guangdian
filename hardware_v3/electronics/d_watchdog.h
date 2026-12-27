/* WHEELTEC D GMR bench adapter. Does not replace physical safety hardware.
 * Keep a SINGLE instance. Protect calls with an appropriate short critical
 * section shared by USART3 and the 100 Hz balance task; never call FreeRTOS
 * APIs from an ISR with an unsupported priority. Times are uint32 ms.
 */
#ifndef GD_D_WATCHDOG_H
#define GD_D_WATCHDOG_H
#include <stdint.h>

typedef struct {
    uint32_t last_good_ms;
    int16_t x,y,w;
    uint8_t have_zero,armed;
} GD_Drive;

static inline void gd_inhibit(GD_Drive *d) {
    d->armed=0; d->have_zero=0;
    d->x=0; d->y=0; d->w=0;
}

static inline int16_t gd_pair(const uint8_t *p) {
    int32_t n=((int32_t)p[0]<<8)+p[1];
    return (int16_t)(n>=32768 ? n-65536 : n);
}

/* Call only from the dedicated wired USART3 command source. */
static inline int gd_rx(GD_Drive *d, const uint8_t *b, unsigned n, uint32_t ms) {
    unsigned i;
    uint8_t x=0;
    int16_t vx,vy,w;
    if(n!=11 || !b || b[0]!=0x7b || b[1] || b[2] || b[10]!=0x7d) return 0;
    for(i=0;i<9;i++) x^=b[i];
    if(x!=b[9]) return 0;
    vx=gd_pair(b+3); vy=gd_pair(b+5); w=gd_pair(b+7);
    if(vx>650 || vx< -650 || vy>650 || vy< -650 || w>250 || w< -250 ||
       1000*((vx<0 ? -vx:vx)+(vy<0 ? -vy:vy))+178*(w<0 ? -w:w)>650000) {
        gd_inhibit(d); return 0;
    }
    if((uint32_t)(ms-d->last_good_ms)>=120u) gd_inhibit(d);
    if(!d->armed && (vx || vy || w)) { d->have_zero=0; return 0; }
    d->last_good_ms=ms;
    d->x=vx; d->y=vy; d->w=w;
    d->have_zero=(!vx && !vy && !w);
    return 1;
}

/* A deliberate local START rising edge may arm only after valid zero frames.
 * No remote messages or automatic retries may set start_edge. On a trip,
 * use a referee-approved restart procedure; otherwise remain inhibited. */
static inline int gd_tick(GD_Drive *d, uint32_t ms, int permit, int start_edge) {
    if(!permit || (uint32_t)(ms-d->last_good_ms)>=120u) {
        gd_inhibit(d); return 0;
    }
    if(!d->armed && d->have_zero && start_edge) d->armed=1;
    return d->armed;
}
#endif
