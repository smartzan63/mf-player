/* GPU-only builds need no Qualcomm SDK or runtime. Never claims NPU support. */
#include "qnn_session.h"
#include <stdio.h>
uint32_t qnn_session_abi_version(void) { return QNN_SESSION_ABI_VERSION; }
int qnn_session_open(const char *runtime_directory,const char *binary_path,const qnn_session_options *options,qnn_session **out,char *err,size_t cap) {
    (void)runtime_directory;(void)binary_path;(void)options;
    if(out)*out=NULL;
    if(err&&cap)snprintf(err,cap,"NPU support is not included in this build");
    return QNN_SESSION_E_LOADER;
}
int qnn_session_get_info(const qnn_session *s,qnn_session_info *out) {(void)s;(void)out;return QNN_SESSION_E_ARGUMENT;}
int qnn_session_get_tensor(const qnn_session *s,uint32_t role,uint32_t index,qnn_session_tensor_desc *out) {(void)s;(void)role;(void)index;(void)out;return QNN_SESSION_E_ARGUMENT;}
int qnn_session_execute(qnn_session *s,const void *const *inputs,const uint64_t *sizes,uint32_t count,void *const *outputs,const uint64_t *out_sizes,uint32_t out_count,char *err,size_t cap) {
    (void)s;(void)inputs;(void)sizes;(void)count;(void)outputs;(void)out_sizes;(void)out_count;(void)err;(void)cap;return QNN_SESSION_E_ARGUMENT;
}
int qnn_session_last_profile(const qnn_session *s,qnn_session_profile *out) {(void)s;(void)out;return QNN_SESSION_E_ARGUMENT;}
int qnn_session_is_poisoned(const qnn_session *s) {(void)s;return QNN_SESSION_E_ARGUMENT;}
int qnn_session_close(qnn_session *s,char *err,size_t cap) {(void)s;(void)err;(void)cap;return QNN_SESSION_OK;}
int qnn_session_register(qnn_session *s,uint32_t is_output,uint32_t index,int32_t fd,uint64_t total,uint64_t offset,uint32_t *id,char *err,size_t cap) {
    (void)s;(void)is_output;(void)index;(void)fd;(void)total;(void)offset;(void)id;(void)err;(void)cap;return QNN_SESSION_E_ARGUMENT;
}
int qnn_session_deregister_all(qnn_session *s,char *err,size_t cap) {(void)s;(void)err;(void)cap;return QNN_SESSION_OK;}
int qnn_session_execute_registered(qnn_session *s,const uint32_t *in,uint32_t count,const uint32_t *out,uint32_t out_count,char *err,size_t cap) {
    (void)s;(void)in;(void)count;(void)out;(void)out_count;(void)err;(void)cap;return QNN_SESSION_E_ARGUMENT;
}
