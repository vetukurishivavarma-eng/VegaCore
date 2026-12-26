/* Compile this harness twice against pinned upstream, unmodified MIT engine.
 * Only forward() is timed. No printf/fwrite included in timed section.
 */
#define main original_main
#include ENGINE
#undef main
#include <sys/resource.h>
#define MAX_STORIES 128
#define MAX_LINE 16384
static double seconds(void) {
    struct timespec t;
    if(clock_gettime(CLOCK_MONOTONIC,&t)) exit(10);
    return t.tv_sec + t.tv_nsec/1e9;
}
int main(int argc,char **argv) {
    if(argc!=7) return 1;
    int cap=atoi(argv[5]), repeats=atoi(argv[6]);
    if(cap<1 || cap>1023 || repeats<1 || repeats>10) return 2;
    Transformer tr;
    Tokenizer tk;
    double start=seconds();
    build_transformer(&tr,argv[1]);
    build_tokenizer(&tk,argv[2],tr.config.vocab_size);
    double load=seconds()-start;
    char line[MAX_LINE];
    int *ids[MAX_STORIES], lens[MAX_STORIES], stories=0, total=0;
    while(fgets(line,sizeof(line),stdin)) {
        if(stories>=MAX_STORIES || (!strchr(line,'\n')&&!feof(stdin))) return 3;
        line[strcspn(line,"\r\n")]=0;
        int *tokens=malloc(sizeof(int)*(strlen(line)+3));
        int n=0;
        if(!tokens) return 4;
        encode(&tk,line,1,0,tokens,&n);
        if(n>cap+1) n=cap+1;
        if(n<2) return 5;
        ids[stories]=tokens;
        lens[stories++]=n;
        total+=n-1;
    }
    if(stories<1) return 6;
    for(int i=0;i<lens[0]-1;i++) forward(&tr,ids[0][i],i);
    FILE *out=fopen(argv[3],"wb"),*targets=fopen(argv[4],"wb");
    if(!out || !targets) return 7;
    double durations[10]={0};
    for(int r=0;r<repeats;r++) {
        for(int j=0;j<stories;j++) {
            for(int i=0;i<lens[j]-1;i++) {
                double t=seconds();
                float *logits=forward(&tr,ids[j][i],i);
                durations[r]+=seconds()-t;
                if(r==0) {
                    if(fwrite(logits,sizeof(float),tr.config.vocab_size,out)!=(size_t)tr.config.vocab_size) return 8;
                    int32_t y=ids[j][i+1];
                    if(fwrite(&y,sizeof(y),1,targets)!=1) return 9;
                }
            }
        }
    }
    fclose(out); fclose(targets);
    struct rusage usage;
    getrusage(RUSAGE_SELF,&usage);
    printf("{\"stories\":%d,\"predictions\":%d,\"load_seconds\":%.9f,\"peak_rss_kib\":%ld,\"forward_seconds\":[",stories,total,load,usage.ru_maxrss);
    for(int r=0;r<repeats;r++) printf("%s%.9f", r?",":"", durations[r]);
    printf("]}\n");
    for(int j=0;j<stories;j++) free(ids[j]);
    free_tokenizer(&tk);
    free_transformer(&tr);
    return 0;
}
