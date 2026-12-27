// Full-history likelihood. The two starting means are private to each listener.
#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <vector>

using Pair = std::array<double,2>;
using Params = std::array<double,4>; // trust rate, shift, log noise, opinion gain
static double phi(double x) {return .39894228040143268*std::exp(-.5*x*x);}
static double cdf(double x) {return .5*std::erfc(-x/std::sqrt(2.));}

// Observed prior z, speaker sign, revised percent, peer (0 or 1), issue.
static double loglik(const double* rows, int n, Pair mu, const Params& q, bool student) {
    double v[]={1.,1.}, c[]={1.,1.,1.};
    const double inv=std::exp(-q[2]);
    double score=-n*q[2];
    for(int i=0;i<n;i++) {
        const double* x=rows+5*i;
        const int e=int(x[3]), j=int(x[4]);
        double g=std::sqrt(1.+v[e]), k=mu[e]/g, h=x[0]*x[1]+q[1];
        double z=cdf(h)*cdf(-k)+cdf(-h)*cdf(k);
        double fw=-std::erf(k/std::sqrt(2.))*phi(h)/z;
        double fm=-std::erf(h/std::sqrt(2.))*phi(k)/z;
        double frac=c[j]/(1.+c[j]), fc=-fw*(fw+h);
        double pred=cdf((x[0]+x[1]*q[3]*frac*fw)/std::sqrt(1.+q[3]*frac*frac*fc));
        double diff=(100*pred-x[2])*inv;
        score-=student?2.5*std::log1p(.25*diff*diff):.5*diff*diff;
        c[j]+=q[3]*c[j]*frac*fc;
        mu[e]+=q[0]*v[e]*fm/g;
        v[e]-=q[0]*v[e]*v[e]*fm*(fm+k)/(1.+v[e]);
    }
    return score; // additive constants cancel within an error family
}

extern "C" double check_score(const double* data, int n, double u, double v,
                             double rate, double a, double sigma, double gain, int student) {
    return loglik(data,n,{u,v},{rate,a,std::log(sigma),gain},student);
}

static double reflect(double x, double lo, double hi) {
    double span=hi-lo;
    return lo+span-std::abs(std::fmod(std::abs(x-lo),2*span)-span);
}

// population 0: U[-1,1], 1: centered with unknown width, 2: both free.
// A centered Gibbs step samples b and d given all the starting edge values.
extern "C" int run_chain(const double* data, int listeners, int n, int steps,
                         int thin, int seed, int population, int gain_free, int student,
                         double fixed_rate, double bound, int positive,
                         const double* start, double* out) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> uniform(0.,1.);
    std::normal_distribution<double> normal;
    auto U=[&](){return uniform(rng);};
    auto N=[&](){return normal(rng);};
    Params q={start[0],start[1],std::log(start[2]),start[3]};
    double b=start[4], d=start[5];
    if(fixed_rate>=0.) q[0]=fixed_rate;
    if(!gain_free) q[3]=1.;
    if(positive) q[1]=std::abs(q[1]);
    std::vector<Pair> edge(listeners);
    std::vector<double> scores(listeners), proposed(listeners);
    auto score=[&](int r,Pair m,Params p){return loglik(data+r*n*5,n,m,p,student);};
    for(int r=0;r<listeners;r++) {
        edge[r]={b+d*(2*U()-1),b+d*(2*U()-1)};
        scores[r]=score(r,edge[r],q);
        if(!std::isfinite(scores[r])) return 1;
    }
    for(int step=0;step<steps;step++) {
        for(int r=0;r<listeners;r++) {
            Pair m=edge[r];
            int which=int(3*U());
            double w=U(), scale=w<.3?.025:(w<.7?.085:.28);
            for(int j=0;j<2;j++) if(j!=which)
                m[j]=w>.94?b+d*(2*U()-1):reflect(m[j]+scale*N(),b-d,b+d);
            double lp=score(r,m,q);
            if(std::log(U())<lp-scores[r]) {
                edge[r]=m;
                scores[r]=lp;
            }
        }
        if(population) {
            double lo=edge[0][0],hi=lo;
            for(auto m:edge) for(double x:m) {
                lo=std::min(x,lo);
                hi=std::max(x,hi);
            }
            if(population==2) {
                double left=std::max(-bound,hi-d),right=std::min(bound,lo+d);
                do {b=left+U()*(right-left);} while(std::log(U())<-.5*b*b);
            }
            // Conditional width density is proportional to d^(-2L) exp(-d^2/2).
            double lower=std::max(hi-b,b-lo);
            double power=2*listeners-1;
            double mass=1.-std::pow(lower/bound,power);
            do {
                d=lower*std::pow(1.-U()*mass,-1./power);
            } while(std::log(U())<.5*(lower*lower-d*d));
        }
        // Mixture of reflected global proposals, with single-coordinate moves.
        Params next=q;
        int component=U()<.55?-1:int(U()*(gain_free?4:3));
        double scale=(component<0?1.:2.)*(U()<.25?.25:(U()<.8?1.:3.));
        if(fixed_rate<0. && component<=0)
            next[0]=reflect(q[0]+scale*.002*N(),0.,1.);
        if(component<0 || component==1)
            next[1]=reflect(q[1]+scale*.023*N(),positive?0.:-2.5,2.5);
        if(component<0 || component==2)
            next[2]=reflect(q[2]+scale*.016*N(),0.,std::log(14.));
        if(gain_free && (component<0 || component==3))
            next[3]=reflect(q[3]+scale*.022*N(),0.,1.);
        double delta=.5*(q[1]*q[1]-next[1]*next[1]);
        for(int r=0;r<listeners;r++) {
            proposed[r]=score(r,edge[r],next);
            delta+=proposed[r]-scores[r];
        }
        if(std::log(U())<delta) {
            q=next;
            scores.swap(proposed);
        }
        if((step+1)%thin==0) {
            double ll=0.;
            for(double s:scores) ll+=s;
            *out++=q[0]; *out++=q[1]; *out++=std::exp(q[2]); *out++=q[3];
            *out++=b; *out++=d; *out++=ll;
            // Likelihood ratio at zero, used only inside a narrow boundary band.
            double log_ratio=0.;
            if(q[0]<=.001) {
                Params zero=q;
                zero[0]=0.;
                for(int r=0;r<listeners;r++) log_ratio+=score(r,edge[r],zero)-scores[r];
            }
            *out++=q[0]<=.001?std::exp(log_ratio):0.;
            for(auto m:edge) for(double x:m) *out++=x;
        }
    }
    return 0;
}
