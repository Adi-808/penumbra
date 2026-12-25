/* By Aditeya Natarajan. */
#include "penumbra.h"
#include <math.h>
#include <string.h>
#include <stddef.h>

#ifdef PEN_FLOAT
#define R(x) x##f
#define SQRT sqrtf
#define SIN sinf
#define COS cosf
#define TANH tanhf
#define CBRT cbrtf
#define ATAN2 atan2f
#define FABS fabsf
#else
#define R(x) x
#define SQRT sqrt
#define SIN sin
#define COS cos
#define TANH tanh
#define CBRT cbrt
#define ATAN2 atan2
#define FABS fabs
#endif

unsigned pen_sizeof_params(void) { return (unsigned)sizeof(pen_params); }
unsigned pen_sizeof_filter(void) { return (unsigned)sizeof(pen_filter); }
unsigned pen_sizeof_window(void) { return (unsigned)sizeof(pen_window); }

/* ---- small vector helpers ---- */
static real dot3(const real a[3], const real b[3]) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }

static void cross3(const real a[3], const real b[3], real o[3]) {
    o[0] = a[1]*b[2] - a[2]*b[1];
    o[1] = a[2]*b[0] - a[0]*b[2];
    o[2] = a[0]*b[1] - a[1]*b[0];
}

static void qmul(const real a[4], const real b[4], real o[4]) {
    real r[4];
    r[0] = a[0]*b[0] - a[1]*b[1] - a[2]*b[2] - a[3]*b[3];
    r[1] = a[0]*b[1] + a[1]*b[0] + a[2]*b[3] - a[3]*b[2];
    r[2] = a[0]*b[2] - a[1]*b[3] + a[2]*b[0] + a[3]*b[1];
    r[3] = a[0]*b[3] + a[1]*b[2] - a[2]*b[1] + a[3]*b[0];
    memcpy(o, r, sizeof r);
}

/* q <- normalized(q * exp(v)) */
static void qrotate(real q[4], const real v[3]) {
    real a = SQRT(dot3(v, v)), e[4], n;
    real s = a < R(1e-4) ? R(0.5) - a*a/R(48.0) : SIN(R(0.5)*a)/a;
    e[0] = COS(R(0.5)*a); e[1] = s*v[0]; e[2] = s*v[1]; e[3] = s*v[2];
    qmul(q, e, q);
    n = SQRT(q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3]);
    for (int i = 0; i < 4; i++) q[i] /= n;
}

static real friction(const pen_params *p, int i, real Om) {
    return p->cv[i]*Om + p->tc[i]*TANH(Om/p->stribeck);
}

/* h = J w + A Jw Om */
static void momentum(const pen_params *p, const real w[3], const real Om[4], real h[3]) {
    for (int i = 0; i < 3; i++) {
        h[i] = p->J[i]*w[i];
        for (int k = 0; k < 4; k++) h[i] += p->A[i][k]*(p->Jw*Om[k]);
    }
}

/* ---- filter ---- */
void pen_filter_init(pen_filter *f, const pen_params *p, const real q0[4]) {
    memset(f, 0, sizeof *f);
    memcpy(f->q, q0, sizeof f->q);
    for (int i = 0; i < 3; i++) {
        f->P[i][i] = R(1e-6);
        f->P[i+3][i+3] = R(1e-4);
        f->P[i+6][i+6] = p->bias0*p->bias0;
    }
    f->use_gyro = f->use_tracker = 1;
}

static void predict(pen_filter *f, const pen_params *p, const real tach[4]) {
    real h[3], wxh[3], w1[3], wm[3], v[3], F[9][9], T[9][9];
    const real dt = p->dt;
    if (!f->have_tach) {
        memcpy(f->tach, tach, sizeof f->tach);
        f->have_tach = 1;
        return;
    }
    momentum(p, f->w, f->tach, h);
    cross3(f->w, h, wxh);
    for (int i = 0; i < 3; i++) {
        real s = 0;
        for (int k = 0; k < 4; k++) s += p->Jw/p->J[i]*p->A[i][k]*(tach[k] - f->tach[k]);
        w1[i] = f->w[i] - s - dt*wxh[i]/p->J[i];
        wm[i] = R(0.5)*(f->w[i] + w1[i]);
        v[i] = wm[i]*dt;
    }
    qrotate(f->q, v);

    memset(F, 0, sizeof F);
    for (int i = 0; i < 9; i++) F[i][i] = 1;
    for (int i = 0; i < 3; i++) {
        /* (i,j,k) cyclic: skew(a)[i][j] = -a[k], skew(a)[i][k] = a[j] */
        int j = (i+1)%3, k = (i+2)%3;
        F[i][j] += dt*wm[k];
        F[i][k] -= dt*wm[j];
        F[i][i+3] = dt;
        F[i+3][j+3] -= dt/p->J[i]*(-f->w[k]*p->J[j] + h[k]);
        F[i+3][k+3] -= dt/p->J[i]*( f->w[j]*p->J[k] - h[j]);
    }
    for (int i = 0; i < 9; i++) for (int j = 0; j < 9; j++) {
        real s = 0;
        for (int k = 0; k < 9; k++) s += F[i][k]*f->P[k][j];
        T[i][j] = s;
    }
    for (int i = 0; i < 9; i++) for (int j = 0; j < 9; j++) {
        real s = 0;
        for (int k = 0; k < 9; k++) s += T[i][k]*F[j][k];
        f->P[i][j] = s;
    }
    for (int i = 0; i < 3; i++) {
        f->P[i][i] += R(1e-12);
        f->P[i+3][i+3] += R(1e-12);
        f->P[i+6][i+6] += p->sig_bias*p->sig_bias;
        for (int j = 0; j < 3; j++) {
            real s = 0;
            for (int k = 0; k < 4; k++) s += p->A[i][k]*p->A[j][k];
            f->P[i+3][j+3] += 2*p->sig_tach*p->sig_tach*(p->Jw/p->J[i])*(p->Jw/p->J[j])*s;
        }
    }
    memcpy(f->w, w1, sizeof w1);
    memcpy(f->tach, tach, sizeof f->tach);
}

/* Update with H = sum of identity blocks starting at columns c1 and (if >= 0) c2. */
static void update(pen_filter *f, int c1, int c2, const real r[3], real var, real white[3]) {
    real HP[3][9], S[3][3], L[3][3] = {{0}}, K[9][3], M[9][9], T[9][9], d[9];
    for (int i = 0; i < 3; i++) for (int j = 0; j < 9; j++)
        HP[i][j] = f->P[c1+i][j] + (c2 >= 0 ? f->P[c2+i][j] : 0);
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++)
        S[i][j] = HP[i][c1+j] + (c2 >= 0 ? HP[i][c2+j] : 0) + (i == j ? var : 0);
    for (int i = 0; i < 3; i++) for (int j = 0; j <= i; j++) {       /* Cholesky S = L L' */
        real s = S[i][j];
        for (int k = 0; k < j; k++) s -= L[i][k]*L[j][k];
        L[i][j] = i == j ? SQRT(s) : s/L[j][j];
    }
    for (int i = 0; i < 3; i++) {
        real s = r[i];
        for (int k = 0; k < i; k++) s -= L[i][k]*white[k];
        white[i] = s/L[i][i];
    }
    for (int c = 0; c < 9; c++) {                                    /* K' = S^-1 H P */
        real y[3];
        for (int i = 0; i < 3; i++) {
            real s = HP[i][c];
            for (int k = 0; k < i; k++) s -= L[i][k]*y[k];
            y[i] = s/L[i][i];
        }
        for (int i = 2; i >= 0; i--) {
            real s = y[i];
            for (int k = i+1; k < 3; k++) s -= L[k][i]*K[c][k];
            K[c][i] = s/L[i][i];
        }
    }
    for (int i = 0; i < 9; i++) d[i] = dot3(K[i], r);
    qrotate(f->q, d);
    for (int i = 0; i < 3; i++) { f->w[i] += d[3+i]; f->b[i] += d[6+i]; }

    memset(M, 0, sizeof M);                                          /* Joseph form */
    for (int i = 0; i < 9; i++) {
        M[i][i] = 1;
        for (int j = 0; j < 3; j++) {
            M[i][c1+j] -= K[i][j];
            if (c2 >= 0) M[i][c2+j] -= K[i][j];
        }
    }
    for (int i = 0; i < 9; i++) for (int j = 0; j < 9; j++) {
        real s = 0;
        for (int k = 0; k < 9; k++) s += M[i][k]*f->P[k][j];
        T[i][j] = s;
    }
    for (int i = 0; i < 9; i++) for (int j = 0; j <= i; j++) {
        real a = 0, b = 0;
        for (int k = 0; k < 9; k++) { a += T[i][k]*M[j][k]; b += T[j][k]*M[i][k]; }
        f->P[i][j] = f->P[j][i] = R(0.5)*(a + b) + var*dot3(K[i], K[j]);
    }
}

int pen_filter_step(pen_filter *f, const pen_params *p, const real gyro[3], const real *tracker,
                   const real tach[4], real rg[3], real rt[3]) {
    int used = 0;
    real r[3];
    predict(f, p, tach);
    if (f->use_gyro) {
        for (int i = 0; i < 3; i++) r[i] = gyro[i] - f->w[i] - f->b[i];
        update(f, 3, 6, r, p->sig_gyro*p->sig_gyro, rg);
        used |= 1;
    }
    if (f->use_tracker && tracker != NULL) {
        real c[4] = {f->q[0], -f->q[1], -f->q[2], -f->q[3]}, e[4];
        qmul(c, tracker, e);
        for (int i = 0; i < 3; i++) r[i] = (e[0] >= 0 ? 2 : -2)*e[i+1];
        update(f, 0, -1, r, p->sig_st*p->sig_st, rt);
        used |= 2;
    }
    return used;
}

/* ---- detector ---- */
static real wh(real x, int k) {
    real v = R(2.0)/(R(9.0)*k);
    return (CBRT(x/k) - (1 - v))/SQRT(v);
}
static real max2(real a, real b) { return a > b ? a : b; }

void pen_window_init(pen_window *d) { memset(d, 0, sizeof *d); }

int pen_window_push(pen_window *d, const pen_params *p, const real *rg, const real *rt,
                   const real u_prev[4], const real tach[4], int slow_tick) {
    if (!d->have_tach) {
        memcpy(d->tach0, tach, sizeof d->tach0);
        d->have_tach = 1;
        return 0;
    }
    if (rg) {
        for (int i = 0; i < 3; i++) d->a_s[i] += rg[i];
        d->a_q += dot3(rg, rg);
    }
    for (int i = 0; i < 4; i++) {
        d->a_u[i] += u_prev[i];
        d->a_f[i] += friction(p, i, tach[i]);
    }
    if (!slow_tick) return 0;

    const int i = d->n % PEN_WINDOW;
    const real T = PEN_SLOW*p->dt, sigw = SQRT(R(2.0))*p->sig_tach*p->Jw/T;
    for (int k = 0; k < 3; k++) {
        d->gs[i][k] = d->a_s[k]/SQRT((real)PEN_SLOW);
        d->tr[i][k] = rt ? rt[k] : 0;
        d->a_s[k] = 0;
    }
    d->gq[i] = d->a_q;
    d->a_q = 0;
    for (int k = 0; k < 4; k++) {
        d->wr[i][k] = (p->Jw*(tach[k] - d->tach0[k])/T - (d->a_u[k] - d->a_f[k])/PEN_SLOW)/sigw;
        d->tach0[k] = tach[k];
        d->a_u[k] = d->a_f[k] = 0;
    }
    d->n++;
    return d->n >= PEN_WINDOW;
}

int pen_window_scores(const pen_window *d, real out[6]) {
    const int W = PEN_WINDOW;
    real gq = 0, tq = 0, sg[3] = {0}, st[3] = {0}, wq[4] = {0}, sw[4] = {0};
    int best = 0;
    for (int i = 0; i < W; i++) {
        gq += d->gq[i];
        tq += dot3(d->tr[i], d->tr[i]);
        for (int k = 0; k < 3; k++) { sg[k] += d->gs[i][k]; st[k] += d->tr[i][k]; }
        for (int k = 0; k < 4; k++) { sw[k] += d->wr[i][k]; wq[k] += d->wr[i][k]*d->wr[i][k]; }
    }
    out[0] = max2(wh(gq, 3*PEN_SLOW*W), wh(dot3(sg, sg)/W, 3));
    out[1] = max2(wh(tq, 3*W), wh(dot3(st, st)/W, 3));
    for (int k = 0; k < 4; k++) out[2+k] = max2(wh(wq[k], W), wh(sw[k]*sw[k]/W, 1));
    for (int k = 1; k < 6; k++) if (out[k] > out[best]) best = k;
    return best;
}

/* ---- guard ---- */
static real clampr(real x, real lo, real hi) { return x < lo ? lo : (x > hi ? hi : x); }

int pen_guard(const pen_params *p, const real q[4], const real w[3], const real Om[4],
             const real u[4], const real sun_i[3], const int healthy[4], real v[4]) {
    const real D0 = R(0.5)*R(0.017453292519943295);
    real s[3], sxb[3], n[3], h[3], wxh[3], wxs[3], sd[3], t[3], a[4], fr[4], lo[4], hi[4], best[4];
    const real *b = p->boresight;
    const real x = q[1], y = q[2], z = q[3], c0 = q[0];
    /* s = R(q)' sun */
    s[0] = (1-2*(y*y+z*z))*sun_i[0] + 2*(x*y+c0*z)*sun_i[1] + 2*(x*z-c0*y)*sun_i[2];
    s[1] = 2*(x*y-c0*z)*sun_i[0] + (1-2*(x*x+z*z))*sun_i[1] + 2*(y*z+c0*x)*sun_i[2];
    s[2] = 2*(x*z+c0*y)*sun_i[0] + 2*(y*z-c0*x)*sun_i[1] + (1-2*(x*x+y*y))*sun_i[2];
    cross3(s, b, sxb);
    const real sn = max2(SQRT(dot3(sxb, sxb)), R(1e-6)), cs = dot3(s, b);
    for (int i = 0; i < 3; i++) n[i] = sxb[i]/sn;
    const real rate = dot3(w, n);
    momentum(p, w, Om, h);
    cross3(w, h, wxh);
    for (int k = 0; k < 4; k++) fr[k] = friction(p, k, Om[k]);
    real c = 0;
    for (int i = 0; i < 3; i++) {
        real af = 0;
        for (int k = 0; k < 4; k++) af += p->A[i][k]*fr[k];
        c += n[i]*(af - wxh[i])/p->J[i];
    }
    cross3(w, s, wxs);
    for (int i = 0; i < 3; i++) sd[i] = -wxs[i];
    cross3(sd, b, t);
    c += (dot3(w, t) - cs*rate*rate)/sn;

    const real d = ATAN2(sn, cs) - p->keepout - p->margin;
    const real k0 = SQRT(2*p->a_brake*D0);
    real kap, slope;
    if (d < D0) { slope = p->a_brake/k0; kap = k0 + slope*(d - D0); }
    else        { kap = SQRT(2*p->a_brake*d); slope = p->a_brake/kap; }
    const real need = -p->gamma*(rate + kap) - slope*rate - c;

    real got = 0, top = 0, l1 = 0;
    for (int k = 0; k < 4; k++) {
        a[k] = 0;
        for (int i = 0; i < 3; i++) a[k] -= p->A[i][k]*n[i]/p->J[i];
        hi[k] = healthy[k] ? p->u_max : 0;
        lo[k] = -hi[k];
        if (healthy[k] && Om[k] >  R(0.98)*p->wheel_max) hi[k] = fr[k];
        if (healthy[k] && Om[k] < -R(0.98)*p->wheel_max) lo[k] = fr[k];
        if (!healthy[k]) a[k] = 0;
        v[k] = clampr(u[k], lo[k], hi[k]);
        best[k] = a[k] > 0 ? hi[k] : (a[k] < 0 ? lo[k] : v[k]);
        got += a[k]*v[k];
        top += a[k]*best[k];
        if (a[k] != 0) l1 = max2(l1, FABS(best[k] - u[k])/FABS(a[k]));
    }
    if (got >= need) return 1;
    if (top < need) { memcpy(v, best, sizeof best); return 0; }
    real l0 = 0;
    for (int it = 0; it < 60; it++) {
        real lam = R(0.5)*(l0 + l1), g = 0;
        for (int k = 0; k < 4; k++) g += a[k]*clampr(u[k] + lam*a[k], lo[k], hi[k]);
        if (g >= need) l1 = lam; else l0 = lam;
    }
    for (int k = 0; k < 4; k++) v[k] = clampr(u[k] + l1*a[k], lo[k], hi[k]);
    return 1;
}
