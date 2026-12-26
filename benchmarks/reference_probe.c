/* Build with the upstream, MIT-licensed llama2.c run.c adjacent to this file.
 * The upstream copyright and license remain with its author.
 * This harness is VegaCore's small numerical cross-check, not a modified engine.
 */
#define main original_main
#include "run.c"
#undef main
int main(int argc,char **argv) {
    if (argc != 2) return 1;
    Transformer tr;
    build_transformer(&tr,argv[1]);
    int tokens[]={1,9038,2501,263,1234,29889,450,350,278,727,526,29889};
    for (int i=0; i<12; i++) {
        float *logits=forward(&tr,tokens[i],i);
        if (fwrite(logits,sizeof(float),tr.config.vocab_size,stdout)!=(size_t)tr.config.vocab_size) return 2;
    }
    free_transformer(&tr);
    return 0;
}
