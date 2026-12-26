/* Run against pinned upstream MIT llama2.c run.c; input is one ASCII story per line.
 * Writes token IDs to stdout and all next-token logits to an output binary.
 */
#define main original_main
#include "run.c"
#undef main
int main(int argc,char **argv) {
    if(argc!=4) return 1;
    Transformer tr;
    Tokenizer tk;
    build_transformer(&tr,argv[1]);
    build_tokenizer(&tk,argv[2],tr.config.vocab_size);
    FILE *out=fopen(argv[3],"wb");
    if(!out) return 2;
    char line[2048];
    int tokens[2048], n;
    while(fgets(line,sizeof(line),stdin)){
        line[strcspn(line,"\r\n")]=0;
        encode(&tk,line,1,0,tokens,&n);
        for(int i=0;i<n;i++) printf("%s%d",i?" ":"",tokens[i]);
        printf("\n");
        for(int i=0;i<n-1;i++){
            float *logits=forward(&tr,tokens[i],i);
            if(fwrite(logits,sizeof(float),tr.config.vocab_size,out)!=(size_t)tr.config.vocab_size) return 3;
        }
    }
    fclose(out);
    free_tokenizer(&tk);
    free_transformer(&tr);
    return 0;
}
