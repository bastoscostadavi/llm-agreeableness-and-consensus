// Numerical integration for two directed peers of a single listener.
// Each row of the design is (probit prior, vote, posterior in points, peer).
#include <algorithm>
#include <cmath>
#include <vector>

static double phi(double x) { return 0.39894228040143268*std::exp(-0.5*x*x); }
static double cdf(double x) { return .5*std::erfc(-x/std::sqrt(2.)); }

// At a fixed observed pre-opinion, the trust path for each source depends on
// just its own initial value. The opinion variance depends on BOTH sources.
extern "C" int residuals(int listeners, int m, double a, double learn, double gain,
                          const double* data, const double* axis, double* out) {
    std::vector<double> fw(8*m), fc(8*m);
    for (int l=0;l<listeners;l++) {
        const double* records=data+36*l;
        int events[8], count=0;
        for (int t=0;t<9;t++) if (records[4*t+3]>=0) {
            if (count==8) return 1;
            events[count++]=t;
        }
        if (count!=8) return 1;
        for (int j=0;j<m;j++) {
            double mu[2]={axis[j],axis[j]}, v[2]={1.,1.};
            for (int k=0;k<8;k++) {
                const double* x=records+4*events[k];
                int e=int(x[3]);
                double h=x[0]*x[1]+a, u=mu[e]/std::sqrt(1+v[e]);
                double Z=cdf(h)*cdf(-u)+cdf(-h)*cdf(u);
                if (!(Z>0)) return 2;
                double w=-std::erf(u/std::sqrt(2.))*phi(h)/Z;
                double f=-std::erf(h/std::sqrt(2.))*phi(u)/Z;
                fw[k*m+j]=w;
                fc[k*m+j]=-w*(w+h);
                mu[e]+=learn*v[e]*f/std::sqrt(1+v[e]);
                v[e]-=learn*v[e]*v[e]*f*(f+u)/(1+v[e]);
                if (!(v[e]>0)) return 3;
            }
        }
        for (int i=0;i<m;i++) for (int j=0;j<m;j++) {
            double c[3]={1.,1.,1.};
            for (int k=0;k<8;k++) {
                int t=events[k];
                const double* x=records+4*t;
                int z=k*m+(x[3]==0?i:j);
                double& v=c[t%3];
                double frac=v/(1+v);
                double p=cdf((x[0]+gain*x[1]*frac*fw[z])/std::sqrt(1+gain*frac*frac*fc[z]));
                *out++=100*p-x[2];
                v+=gain*v*frac*fc[z];
                if (!(v>0 && std::isfinite(p))) return 4;
            }
        }
    }
    return 0;
}

// The normalizing constants (independent of the initial pair) are added in Python.
static inline double kernel(const double* r, double ivar, bool robust, int n) {
    if (robust) {
        // Independent Student t with four degrees of freedom.
        double q=1;
        for (int t=0;t<n;t++) q*=1+.25*ivar*r[t]*r[t];
        return 1/(q*q*std::sqrt(q));
    }
    double q=0;
    for (int t=0;t<n;t++) q+=r[t]*r[t];
    return std::exp(-.5*ivar*q);
}

// Integrate over all square supports [i,j]^2 using the product trapezoid.
// Accumulate nonnegative cell masses along successive rows and columns.
// No subtraction of nearly equal cumulative likelihoods in the tails.
static void squares(int m, const double* f, double* total, double* box) {
    std::fill(total,total+m,0.);
    for (int j=0;j<m;j++) {
        box[j*m+j]=f[j*m+j];
        double border=0.;
        for (int i=j-1;i>=0;i--) {
            int z=j*m+i, w=i*m+j;
            border+=.25*(f[z]+f[z+1]+f[z-m]+f[z-m+1]);
            if (i+1<j) border+=.25*(f[w]+f[w-1]+f[w+m]+f[w+m-1]);
            total[i]+=border;
            box[j*m+i]=total[i]/((j-i)*(j-i));
        }
    }
}

extern "C" void evidence(int groups, int m, int nb, int nw, int ns, int robust,
                         const double* errors, const double* sigma, double* out) {
    const int size=nb*nw, block=ns*size;
    std::fill(out,out+(groups+1)*block,0.);
    std::vector<double> values(m*m), total(m), box(m*m), ss(m*m), first(m), second(m);
    for (int l=0;l<3*groups;l++) {
        const double* r=errors+8*m*m*l;
        if (!robust) for (int k=0;k<m*m;k++) {
            double sum=0.;
            for (int t=0;t<8;t++) sum+=r[8*k+t]*r[8*k+t];
            ss[k]=-.5*sum;
        }
        for (int s=0;s<ns;s++) {
            double v=1/(sigma[s]*sigma[s]);
            if (robust) {
                for (int k=0;k<m*m;k++) values[k]=kernel(r+8*k,v,true,8);
            } else {
                for (int k=0;k<m*m;k++) values[k]=std::exp(v*ss[k]);
            }
            squares(m,values.data(),total.data(),box.data());
            // First two reports are on distinct fresh issues and different peers.
            for (int k=0;k<m;k++) {
                first[k]=kernel(r+8*(k*m+k),v,robust,1);
                second[k]=kernel(r+8*(k*m+k)+1,v,robust,1);
            }
            double* full=out+s*size;
            double* change=full+block*(1+l/3);
            for (int b=0;b<nb;b++) {
                int c=b+nw-1;
                double x=0., y=0.;
                for (int d=0;d<nw;d++) {
                    int i=c-d, j=c+d;
                    double early;
                    if (d) {
                        x+=.5*(first[i]+first[i+1]+first[j]+first[j-1]);
                        y+=.5*(second[i]+second[i+1]+second[j]+second[j-1]);
                        early=x*y/(4.*d*d);
                    } else early=first[c]*second[c];
                    double logp=std::log(std::max(box[j*m+i],1e-300));
                    *full+++=logp;
                    *change+++=std::log(std::max(early,1e-300))-logp;
                }
            }
        }
    }
}

// Sample a joint pair of starting values from its conditional posterior.
// Every draw has a common shift, center, width and observation scale across listeners.
extern "C" int sample_pairs(int listeners, int m, int n, int robust,
                            const double* errors, const int* nodes, const double* sigma,
                            const double* uniforms, int* out) {
    std::vector<double> cdf(m*m);
    for (int l=0;l<listeners;l++) {
        const double* r=errors+8*m*m*l;
        for (int k=0;k<n;k++) {
            int center=m/2+nodes[4*k+2], w=nodes[4*k+3], d=2*w+1;
            int lo=center-w, hi=center+w;
            if (lo<0 || hi>=m) return 1;
            double s=sigma[nodes[4*k+1]], total=0.;
            int ix=0;
            for (int i=lo;i<=hi;i++) for (int j=lo;j<=hi;j++) {
                double weight=(i==lo||i==hi?.5:1.)*(j==lo||j==hi?.5:1.);
                total+=weight*kernel(r+8*(i*m+j),1/(s*s),robust,8);
                cdf[ix++]=total;
            }
            if (!(total>0)) return 2;
            int id=k*listeners+l;
            int z=std::upper_bound(cdf.begin(),cdf.begin()+ix,uniforms[id]*total)-cdf.begin();
            z=std::min(z,ix-1);
            out[2*id]=lo+z/d;
            out[2*id+1]=lo+z%d;
        }
    }
    return 0;
}
