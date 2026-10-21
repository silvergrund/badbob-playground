#ifndef BADBOB_WINDOW_NATIVE_H
#define BADBOB_WINDOW_NATIVE_H
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int failed;
    double value;
    char message[1024];
} BBWindowStatus;

BBWindowStatus bb_window_open(const char *name);
BBWindowStatus bb_window_show(const char *name, void *matrix);
BBWindowStatus bb_window_poll(void);
BBWindowStatus bb_window_visible(const char *name);
BBWindowStatus bb_window_close(const char *name);

#ifdef __cplusplus
}
#endif
#endif
