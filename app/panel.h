/* SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include <stdint.h>
#include <stdio.h>

/* Five column glyphs, least significant bit at the top. */
static void label(uint32_t *dst, unsigned x, unsigned y, uint32_t color, const char *s) {
    static const uint8_t glyphs[][5] = {
        {62,81,73,69,62},{0,66,127,64,0},{66,97,81,73,70},{34,65,73,73,54},
        {24,20,18,127,16},{39,69,69,69,57},{60,74,73,73,48},{1,113,9,5,3},
        {54,73,73,73,54},{6,73,73,41,30},
        {126,9,9,9,126},{127,73,73,73,54},{62,65,65,65,34},{127,65,65,34,28},
        {127,73,73,73,65},{127,9,9,9,1},{62,65,73,73,122},{127,8,8,8,127},
        {0,65,127,65,0},{32,64,65,63,1},{127,8,20,34,65},{127,64,64,64,64},
        {127,2,12,2,127},{127,4,8,16,127},{62,65,65,65,62},{127,9,9,9,6},
        {62,65,81,33,94},{127,9,25,41,70},{38,73,73,73,50},{1,1,127,1,1},
        {63,64,64,64,63},{31,32,64,32,31},{63,64,56,64,63},{99,20,8,20,99},
        {3,4,120,4,3},{97,81,73,69,67},{0,0,0,0,0},{64,32,16,8,4},{8,8,8,8,8}
    };
    for (;*s && x+10<=960 && y+14<=544;s++,x+=12) {
        int c=*s;
        if (c>='a' && c<='z') c-=32;
        unsigned id = c>='A'&&c<='Z' ? c-'A'+10 : c>='0'&&c<='9' ? c-'0' : c=='/' ? 37 : c=='-' ? 38 : 36;
        for (unsigned i=0;i<5;i++) for (unsigned j=0;j<7;j++) if (glyphs[id][i]&(1<<j)) {
            uint32_t *p=dst+(y+j*2)*960+x+i*2;
            p[0]=p[1]=p[960]=p[961]=color;
        }
    }
}

static void panel(uint32_t *dst, unsigned mode, unsigned scale, unsigned view, int menu,
                  unsigned elapsed, unsigned errors, unsigned passed, const int results[][2]) {
    const uint32_t white=0xfff1e9d9, mint=0xffa4ef60, red=0xff526aff, cyan=0xfff1c446;
    static const char *views[]={"GPU","REFERENCE","XOR","ALPHA"};
    char text[100];
    for (unsigned i=0;i<960*40;i++) dst[i]=0xff22170b;
    snprintf(text,sizeof(text),"%02u/%u  %-21s %ux  %-10s %u US  %u DIFF  %u/%u PASS",mode+1,CASES,names[mode],scale,views[view],elapsed,errors,passed,CASES*2);
    label(dst,14,13,errors?red:white,text);
    if (!menu) return;
    for (unsigned y=40;y<544;y++) for (unsigned x=0;x<480;x++) dst[y*960+x]=0xff241a0f;
    label(dst,16,56,cyan,"GE CASES                 1X    2X");
    unsigned first=mode/16*16;
    for (unsigned i=first;i<first+16 && i<CASES;i++) {
        unsigned y=83+23*(i-first);
        if (mode==i) for (unsigned j=0;j<21*960;j++) if (j%960<480) dst[(y-3)*960+j]=0xff59472a;
        snprintf(text,sizeof(text),"%02u %-21s",i+1,names[i]);
        label(dst,16,y,mode==i?mint:white,text);
        for (unsigned s=0;s<2;s++) {
            int r=results[i][s];
            label(dst,316+72*s,y,r<0?red:r?mint:white,r<0?"FAIL":r?"PASS":"-");
        }
    }
    label(dst,16,458,cyan,"UP DOWN SELECT   L R PAGE   X RUN");
    label(dst,16,480,white,"CIRCLE ALL    SQUARE VIEW");
    label(dst,16,502,white,"TRIANGLE SCALE   SELECT PANEL");
    label(dst,16,524,white,"START EXIT");
}
