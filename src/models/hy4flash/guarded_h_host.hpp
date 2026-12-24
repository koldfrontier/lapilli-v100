#pragma once
// Host-only policy and bounded hash child: also exercised without CUDA.
#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
extern char **environ;
namespace basalt::models::hy4flash::hhost {
inline bool enabled(const char* s) { return s && std::strcmp(s,"1")==0; }
inline bool selected(int caller,int k,int n) {
    return ((caller==0||caller==1)&&k==1536&&n==3072) ||
           (caller==2&&(k==8192||k==16384)&&n==3072) ||
           (caller==3&&k==3072&&n==16384);
}
inline bool shape(int caller,int k,int n,int t) {
    if(t!=2047 && t!=2048)return false;
    return selected(caller,k,n);
}
inline bool add(uint64_t& a,uint64_t b=1) { if(b>UINT64_MAX-a)return false;a+=b;return true; }
struct WeightCounts {
    uint64_t nan=0,posinf=0,neginf=0,overflow=0,blocks=0;
    bool clean()const{return !(nan||posinf||neginf||overflow);}
};
inline void scan_q8(const uint8_t* p,size_t n,WeightCounts& c) {
    if(!p||n%34)throw std::runtime_error("H certificate block alignment");
    for(size_t i=0;i<n;i+=34){
        uint16_t h;std::memcpy(&h,p+i,2);++c.blocks;
        if((h&0x7c00)==0x7c00){if(h&1023)++c.nan;else if(h&0x8000)++c.neginf;else ++c.posinf;continue;}
        int e=(h>>10)&31,m=h&1023;
        double d=e?std::ldexp(double(1024+m),e-25):std::ldexp(double(m),-24);
        if(h&0x8000)d=-d;
        for(int j=0;j<32;++j){int8_t q;std::memcpy(&q,p+i+2+j,1);c.overflow+=std::abs(d*int(q))>65504.;}
    }
}
class HashChild {
    int input_=-1,output_=-1;pid_t pid_=-1;uint64_t bytes_=0;
    std::string output_text_;std::chrono::steady_clock::time_point deadline_;
    static void close_fd(int& fd)noexcept{if(fd>=0){::close(fd);fd=-1;}}
    void time_left(){if(std::chrono::steady_clock::now()>=deadline_)throw std::runtime_error("H hash child deadline");}
    void drain(){char b[128];for(;;){ssize_t n=::read(output_,b,sizeof(b));
        if(n>0){if(output_text_.size()+size_t(n)>128)throw std::runtime_error("H hash output cap");output_text_.append(b,size_t(n));}
        else if(n==0)return;
        else if(errno==EINTR)continue;
        else if(errno==EAGAIN||errno==EWOULDBLOCK)return;
        else throw std::runtime_error("H hash output read");}}
    // A broken child pipe must not deliver SIGPIPE to the serving process.
    struct PipeSignal {
        sigset_t old{},one{};bool prior=false,active=false;
        PipeSignal(){sigemptyset(&one);sigaddset(&one,SIGPIPE);sigset_t pending;
            if(pthread_sigmask(SIG_BLOCK,&one,&old))throw std::runtime_error("H hash SIGPIPE mask");
            active=true;
            if(sigpending(&pending)==0)prior=sigismember(&pending,SIGPIPE)==1;}
        ~PipeSignal(){if(!active)return;if(!prior){timespec zero{};while(sigtimedwait(&one,nullptr,&zero)<0&&errno==EINTR){}}
            pthread_sigmask(SIG_SETMASK,&old,nullptr);}
    };
public:
    // Fixed executable, no shell, no filenames from model/user text. Runtime admission
    // pins this executable's resolved path/hash. One 30-second deadline per tensor.
    HashChild():deadline_(std::chrono::steady_clock::now()+std::chrono::seconds(30)) {
        int in[2]={-1,-1},out[2]={-1,-1};posix_spawn_file_actions_t fa;bool actions=false;
        try{
            if(pipe2(in,O_CLOEXEC)||pipe2(out,O_CLOEXEC))throw std::runtime_error("H hash pipe");
            if(posix_spawn_file_actions_init(&fa))throw std::runtime_error("H hash actions");
            actions=true;
            auto action=[](int rc){if(rc)throw std::runtime_error("H hash child file action");};
            action(posix_spawn_file_actions_adddup2(&fa,in[0],STDIN_FILENO));
            action(posix_spawn_file_actions_adddup2(&fa,out[1],STDOUT_FILENO));
            action(posix_spawn_file_actions_addclose(&fa,in[1]));
            action(posix_spawn_file_actions_addclose(&fa,out[0]));
            action(posix_spawn_file_actions_addclose(&fa,in[0]));
            action(posix_spawn_file_actions_addclose(&fa,out[1]));
            char path[]="/usr/bin/sha256sum";char* argv[]={path,nullptr};
            pid_t child=-1;
            if(posix_spawn(&child,path,&fa,nullptr,argv,environ))throw std::runtime_error("H hash spawn");
            pid_=child;
            posix_spawn_file_actions_destroy(&fa);actions=false;
            close_fd(in[0]);close_fd(out[1]);input_=in[1];in[1]=-1;output_=out[0];out[0]=-1;
            if(fcntl(input_,F_SETFL,O_NONBLOCK)<0||fcntl(output_,F_SETFL,O_NONBLOCK)<0)throw std::runtime_error("H hash nonblocking");
        }catch(...){if(actions)posix_spawn_file_actions_destroy(&fa);for(int&fd:in)close_fd(fd);for(int&fd:out)close_fd(fd);stop();throw;}
    }
    HashChild(const HashChild&)=delete;HashChild&operator=(const HashChild&)=delete;
    ~HashChild(){stop();}
    void stop()noexcept{
        close_fd(input_);close_fd(output_);
        if(pid_>0){int status=0;pid_t r;do{r=waitpid(pid_,&status,WNOHANG);}while(r<0&&errno==EINTR);
            if(r==0){kill(pid_,SIGKILL);do{r=waitpid(pid_,&status,0);}while(r<0&&errno==EINTR);}pid_=-1;}
    }
    void write(const uint8_t* p,size_t n){PipeSignal signal;
        while(n){time_left();drain();ssize_t w=::write(input_,p,n);
            if(w>0){p+=w;n-=size_t(w);if(!add(bytes_,uint64_t(w)))throw std::runtime_error("H hash byte overflow");continue;}
            if(w<0&&errno==EINTR)continue;
            if(w<0&&(errno==EAGAIN||errno==EWOULDBLOCK)){pollfd f{input_,POLLOUT,0};int rc=poll(&f,1,25);if(rc<0&&errno!=EINTR)throw std::runtime_error("H hash poll");continue;}
            throw std::runtime_error("H hash pipe write");}
    }
    std::string finish(uint64_t expected){
        if(pid_<=0||input_<0||output_<0)throw std::runtime_error("H hash child is not live");
        close_fd(input_);int status=0;
        for(;;){time_left();drain();pid_t r=waitpid(pid_,&status,WNOHANG);
            if(r==pid_){pid_=-1;break;}if(r<0&&errno!=EINTR)throw std::runtime_error("H hash wait");
            pollfd f{output_,POLLIN,0};if(poll(&f,1,25)<0&&errno!=EINTR)throw std::runtime_error("H hash finish poll");}
        drain();close_fd(output_);
        if(!WIFEXITED(status)||WEXITSTATUS(status)!=0||bytes_!=expected||output_text_.size()!=68||output_text_.substr(64)!="  -\n"||
           !std::all_of(output_text_.begin(),output_text_.begin()+64,[](char c){return(c>='0'&&c<='9')||(c>='a'&&c<='f');}))
            throw std::runtime_error("H hash digest/exit/byte contract");
        return output_text_.substr(0,64);
    }
};
}
