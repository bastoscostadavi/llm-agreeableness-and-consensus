// Fast K=3 version of Society.step for paired scans. Config = width, -mean_mu, a[, opinion gain, trust gain].
// Random inputs come from Python. No RNG state is shared across workers.
#include <cmath>
#include <algorithm>
#include <vector>

static double dot(const double* x, const double* y) {
    return x[0]*y[0] + x[1]*y[1] + x[2]*y[2];
}

static double cdf(double x) { return 0.5*std::erfc(-x/std::sqrt(2.)); }
static double pdf(double x) { return 0.39894228040143268*std::exp(-0.5*x*x); }

extern "C" int sweep3(int n, int p, int nc, int nt, const double* x, const double* init,
                     const double* noise, const int* schedule, const double* configs,
                     const int* times, double* results, int fields, int stride) {
    if (stride!=3 && stride!=5) return 1;
    if (fields!=3 && fields!=9) return 1;
    for(int j=0; j<nc; ++j) {
        std::vector<double> w(init,init+3*n), C(n*9,0.), mu(n*n), V(n*n,1.);
        for(int i=0;i<3*n;++i) C[3*i+i%3]=1.;
        for(int i=0;i<n*n;++i) mu[i]=configs[stride*j]*noise[i]-configs[stride*j+1];
        double shift=configs[stride*j+2];
        const double opinion = stride==5 ? configs[stride*j+3] : 1.;
        const double trust_rate = stride==5 ? configs[stride*j+4] : 1.;
        int t=0;
        for(int it=0;it<nt;++it) {
            for(;t<times[it];++t) {
                int e=schedule[3*t], r=schedule[3*t+1], edge=r*n+e;
                const double* a=x+3*schedule[3*t+2];
                double* b=w.data()+3*r;
                double* c=C.data()+9*r;
                double& m=mu[edge];
                double& v=V[edge];
                double u[3]={dot(c,a),dot(c+3,a),dot(c+6,a)};
                double s=dot(w.data()+3*e,a)>=0 ? 1. : -1.;
                double gc=std::sqrt(1.+dot(u,a)), gv=std::sqrt(1.+v);
                double h=s*dot(b,a)/gc+shift, k=m/gv;
                double Z=cdf(h)*cdf(-k)+cdf(-h)*cdf(k);
                if(!(Z>0)) return 1;
                double fw=-std::erf(k/std::sqrt(2.))*pdf(h)/Z;
                double fm=-std::erf(h/std::sqrt(2.))*pdf(k)/Z;
                double dw=s*fw/gc, dc=-fw*(fw+h)/(gc*gc);
                for(int l=0;l<3;++l) {
                    b[l]+=opinion*dw*u[l];
                    for(int z=0;z<3;++z) c[3*l+z]+=opinion*dc*u[l]*u[z];
                }
                m+=trust_rate*(v*fm/gv);
                v-=trust_rate*(v*v*fm*(fm+k)/(gv*gv));
            }
            // Each row of votes must equal the first row or its global reverse.
            bool unanimous=true, two=true;
            double pair=0.;
            for(int i=0;i<p;++i) {
                int count=0;
                bool base=dot(w.data(),x+3*i)>=0.;
                for(int r=0;r<n;++r) {
                    bool yes=dot(w.data()+3*r,x+3*i)>=0.;
                    count+=yes;
                    bool opposite=(dot(w.data()+3*r,x)>=0.)!=(dot(w.data(),x)>=0.);
                    two = two && ((yes!=base)==opposite);
                }
                unanimous=unanimous && (count==0 || count==n);
                pair+=1.-2.*count*(n-count)/(n*(n-1));
            }
            double* dst=results+(it*nc+j)*fields;
            dst[0]=unanimous; dst[1]=two && !unanimous; dst[2]=pair/p;
            if (fields==9) {
                // Unordered off-diagonal pairs. Use the full vectors before projection.
                double rho=0., trust=0., alignment=0., square=0.;
                const double pairs=n*(n-1)/2.;
                for(int i=0;i<n;++i) {
                    const double* a=w.data()+3*i;
                    for(int l=0;l<i;++l) {
                        const double* b=w.data()+3*l;
                        double norm=std::sqrt(dot(a,a)*dot(b,b));
                        if(!(norm>0.)) return 1;
                        double overlap=dot(a,b)/norm;
                        int ab=i*n+l, ba=l*n+i;
                        double eta=-.5*(std::erf(mu[ab]/std::sqrt(2*(1+V[ab])))
                                       +std::erf(mu[ba]/std::sqrt(2*(1+V[ba]))));
                        rho+=overlap;
                        square+=overlap*overlap;
                        trust+=eta;
                        alignment+=overlap*eta;
                    }
                }
                dst[3]=rho/pairs;
                dst[4]=trust/pairs;
                dst[5]=alignment/pairs;
                dst[6]=square/pairs;
                dst[7]=std::sqrt(std::max(0.,(1.+(n-1)*dst[3])/n));
                dst[8]=dst[5]-dst[3]*dst[4];
            }
        }
    }
    return 0;
}
