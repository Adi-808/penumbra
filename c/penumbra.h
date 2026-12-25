/* By Aditeya Natarajan. */
/* Penumbra flight core in portable C99: attitude filter, chi-square fault detector and sun guard.
 * No heap, no globals, no I/O. Define PEN_FLOAT for single precision (e.g. an ESP32 FPU). */
#ifndef PENUMBRA_H
#define PENUMBRA_H

#ifdef PEN_FLOAT
typedef float real;
#else
typedef double real;
#endif

#define PEN_WINDOW 20
#define PEN_SLOW 5

typedef struct {
    real J[3], A[3][4], Jw, dt;                 /* diagonal inertia, wheel axes */
    real cv[4], tc[4], stribeck;                /* wheel friction */
    real sig_gyro, sig_bias, sig_st, sig_tach, bias0;
    real u_max, wheel_max;
    real boresight[3], keepout, margin, a_brake, gamma;
} pen_params;

typedef struct {
    real q[4], w[3], b[3], P[9][9], tach[4];
    int have_tach, use_gyro, use_tracker;
} pen_filter;

typedef struct {
    real gs[PEN_WINDOW][3], gq[PEN_WINDOW], tr[PEN_WINDOW][3], wr[PEN_WINDOW][4];
    real a_s[3], a_q, a_u[4], a_f[4], tach0[4];
    int have_tach, n;
} pen_window;

unsigned pen_sizeof_params(void);
unsigned pen_sizeof_filter(void);
unsigned pen_sizeof_window(void);

void pen_filter_init(pen_filter *f, const pen_params *p, const real q0[4]);
/* tracker may be NULL. rg/rt receive whitened innovations. Return bit 0: gyro used, bit 1: tracker. */
int pen_filter_step(pen_filter *f, const pen_params *p, const real gyro[3], const real *tracker,
                   const real tach[4], real rg[3], real rt[3]);

void pen_window_init(pen_window *d);
/* rg or rt may be NULL. Returns 1 when a full window is ready to be scored. */
int pen_window_push(pen_window *d, const pen_params *p, const real *rg, const real *rt,
                   const real u_prev[4], const real tach[4], int slow_tick);
/* Six scores: gyro, tracker, wheels 0-3. Returns the index of the largest. */
int pen_window_scores(const pen_window *d, real out[6]);

/* Writes the safe motor command to v. Returns 1 if the constraint could be met. */
int pen_guard(const pen_params *p, const real q[4], const real w[3], const real Om[4],
             const real u[4], const real sun_i[3], const int healthy[4], real v[4]);
#endif
