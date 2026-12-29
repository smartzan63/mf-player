/*
 * MF Player QNN HTP context/session shim.
 *
 * Typed against the QAIRT 2.49 headers (core API 2.38.0, HTP backend API
 * 5.49.0, system API 1.13.0). Loads a prepared HTP context binary, retrieves
 * its single graph and executes it with caller-owned raw buffers. No graph
 * construction, no CPU/GPU backend, no libQnnHtpPrepare.
 *
 * Loader policy: libQnnHtp.so and libQnnSystem.so are opened by explicit
 * <runtime_directory>/<name> paths with RTLD_NOW|RTLD_LOCAL and are never
 * dlclose()d (an earlier runtime unload crashed). The process is bound to the
 * first runtime directory that maps a DSO.
 */
#define _GNU_SOURCE
#include "qnn_session.h"

#include <dlfcn.h>
#include <assert.h>
#include <stdbool.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "HTP/QnnHtpCommon.h"
#include "HTP/QnnHtpDevice.h"
#include "HTP/QnnHtpMem.h"
#include "HTP/QnnHtpProfile.h"
#include "QnnInterface.h"
#include "System/QnnSystemInterface.h"

_Static_assert(sizeof(qnn_session_options) == QNN_SESSION_OPTIONS_SIZE, "options layout");
_Static_assert(sizeof(qnn_session_tensor_desc) == QNN_SESSION_TENSOR_DESC_SIZE, "tensor layout");
_Static_assert(sizeof(qnn_session_info) == QNN_SESSION_INFO_SIZE, "info layout");
_Static_assert(sizeof(qnn_session_profile) == QNN_SESSION_PROFILE_SIZE, "profile layout");
_Static_assert(QNN_SESSION_MAX_NAME <= sizeof(((qnn_session_info *)0)->graph_name), "graph name");

#define PROFILE_MAX_DEPTH 8u
#define PROFILE_MAX_EVENTS 65536u

typedef Qnn_ErrorHandle_t (*get_providers_fn)(const QnnInterface_t ***, uint32_t *);
typedef Qnn_ErrorHandle_t (*get_system_providers_fn)(const QnnSystemInterface_t ***, uint32_t *);

typedef struct {
    qnn_session_tensor_desc desc; /* owns name and dimensions */
    Qnn_Tensor_t tensor;          /* execution template; points into desc */
    uint32_t element_size;
} owned_tensor;

struct qnn_session {
    Qnn_LogHandle_t log;
    Qnn_BackendHandle_t backend;
    Qnn_DeviceHandle_t device;
    Qnn_ContextHandle_t context;
    Qnn_GraphHandle_t graph;
    QnnHtpDevice_PerfInfrastructure_t perf;
    uint32_t power_id;
    int power_owned;
    uint32_t profile_level;
    int poisoned;
    qnn_session_info info;
    qnn_session_profile last_profile;
    uint32_t input_count;
    uint32_t output_count;
    owned_tensor inputs[QNN_SESSION_MAX_TENSORS];
    owned_tensor outputs[QNN_SESSION_MAX_TENSORS];
    Qnn_Tensor_t exec_inputs[QNN_SESSION_MAX_TENSORS];
    Qnn_Tensor_t exec_outputs[QNN_SESSION_MAX_TENSORS];
    /* Registered shared buffers (qnn_session_register) and their tensor. */
    uint32_t mem_count;
    Qnn_MemHandle_t mem[QNN_SESSION_MAX_MEM];
    uint32_t mem_is_output[QNN_SESSION_MAX_MEM];
    uint32_t mem_index[QNN_SESSION_MAX_MEM];
};

/* ---- process-wide state, guarded by g_lock ---- */
enum { LOADER_UNLOADED = 0, LOADER_READY = 1, LOADER_FAILED = 2 };
static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static int g_loader_state = LOADER_UNLOADED;
static char g_loader_failure[QNN_SESSION_ERROR_CAPACITY];
static char g_runtime_dir[PATH_MAX];
static void *g_htp_dso;    /* retained until process exit by design */
static void *g_system_dso; /* retained until process exit by design */
static QNN_INTERFACE_VER_TYPE g_qnn;
static QNN_SYSTEM_INTERFACE_VER_TYPE g_sys;
static qnn_session_info g_provider_info; /* provider/system fields only */

__attribute__((format(printf, 3, 4))) static void set_err(char *err, size_t cap,
                                                          const char *fmt, ...) {
    if (!err || cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, cap, fmt, ap);
    va_end(ap);
}

static void copy_text(char *dst, size_t cap, const char *src) {
    if (cap == 0) return;
    if (!src) src = "(null)";
    size_t n = strnlen(src, cap - 1);
    memcpy(dst, src, n);
    dst[n] = '\0';
}

static const char *qnn_message(Qnn_ErrorHandle_t status) {
    const char *msg = NULL;
    if (g_loader_state == LOADER_READY && g_qnn.errorGetMessage &&
        g_qnn.errorGetMessage(status, &msg) == QNN_SUCCESS && msg)
        return msg;
    return "no message";
}

#define QNN_FAIL(err, cap, stage, status)                                                    \
    set_err((err), (cap), "stage=%s qnn_status=%" PRIu64 " hex=0x%" PRIx64 " code=%" PRIu64 \
            " message=%s",                                                                  \
            (stage), (uint64_t)(status), (uint64_t)(status),                                \
            (uint64_t)QNN_GET_ERROR_CODE(status), qnn_message(status))

static void vendor_log(const char *fmt, QnnLog_Level_t level, uint64_t timestamp, va_list args) {
    fprintf(stderr, "qnn_session vendor level=%d timestamp=%" PRIu64 " ", (int)level, timestamp);
    vfprintf(stderr, fmt, args);
    fputc('\n', stderr);
}

/* ---- environment ---- */

static int path_list_contains(const char *list, const char *dir) {
    size_t dir_len = strlen(dir);
    const char *p = list;
    while (*p) {
        const char *end = strchr(p, ';');
        size_t len = end ? (size_t)(end - p) : strlen(p);
        if (len == dir_len && memcmp(p, dir, len) == 0) return 1;
        if (!end) break;
        p = end + 1;
    }
    return 0;
}

/* ADSP_LIBRARY_PATH is the only environment variable touched, once, before the
 * first HTP dlopen, and only if it does not already list the directory. */
static int ensure_adsp_path(const char *dir, uint32_t flags, char *err, size_t cap) {
    const char *current = getenv("ADSP_LIBRARY_PATH");
    if (current && path_list_contains(current, dir)) return QNN_SESSION_OK;
    if (flags & QNN_SESSION_FLAG_KEEP_ENVIRONMENT) {
        set_err(err, cap,
                "stage=environment ADSP_LIBRARY_PATH=%s does not list runtime directory %s and "
                "KEEP_ENVIRONMENT was requested",
                current ? current : "(unset)", dir);
        return QNN_SESSION_E_LOADER;
    }
    size_t need = strlen(dir) + 1 + (current && *current ? strlen(current) + 1 : 0);
    char *value = malloc(need);
    if (!value) {
        set_err(err, cap, "stage=environment allocation failed");
        return QNN_SESSION_E_ALLOC;
    }
    if (current && *current)
        snprintf(value, need, "%s;%s", dir, current);
    else
        snprintf(value, need, "%s", dir);
    int rc = setenv("ADSP_LIBRARY_PATH", value, 1);
    int saved = errno;
    free(value);
    if (rc != 0) {
        set_err(err, cap, "stage=environment setenv(ADSP_LIBRARY_PATH) errno=%d", saved);
        return QNN_SESSION_E_LOADER;
    }
    return QNN_SESSION_OK;
}

/* ---- loader ---- */

static int join_path(char *out, size_t cap, const char *dir, const char *name) {
    int n = snprintf(out, cap, "%s/%s", dir, name);
    return n > 0 && (size_t)n < cap;
}

static int open_dso(const char *dir, const char *name, void **out, char *err, size_t cap) {
    char path[PATH_MAX];
    if (!join_path(path, sizeof(path), dir, name)) {
        set_err(err, cap, "stage=dlopen:%s path too long", name);
        return QNN_SESSION_E_ARGUMENT;
    }
    dlerror();
    void *handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
        const char *why = dlerror();
        set_err(err, cap, "stage=dlopen path=%s error=%s", path, why ? why : "unknown");
        return QNN_SESSION_E_LOADER;
    }
    *out = handle;
    return QNN_SESSION_OK;
}

/* Confirms the symbol came from the requested file, not a same-soname DSO
 * that happened to be mapped already. */
static int verify_origin(void *symbol, const char *dir, const char *name, char *err, size_t cap) {
    char want[PATH_MAX], want_real[PATH_MAX], got_real[PATH_MAX];
    Dl_info info;
    if (!join_path(want, sizeof(want), dir, name)) {
        set_err(err, cap, "stage=dladdr:%s path too long", name);
        return QNN_SESSION_E_ARGUMENT;
    }
    if (!dladdr(symbol, &info) || !info.dli_fname) {
        set_err(err, cap, "stage=dladdr:%s could not resolve mapping", name);
        return QNN_SESSION_E_LOADER;
    }
    if (!realpath(want, want_real)) copy_text(want_real, sizeof(want_real), want);
    if (!realpath(info.dli_fname, got_real)) copy_text(got_real, sizeof(got_real), info.dli_fname);
    if (strcmp(want_real, got_real) != 0) {
        set_err(err, cap, "stage=dladdr:%s symbol mapped from %s, expected %s", name, got_real,
                want_real);
        return QNN_SESSION_E_LOADER;
    }
    return QNN_SESSION_OK;
}

static int select_htp_provider(char *err, size_t cap) {
    dlerror();
    void *sym = dlsym(g_htp_dso, "QnnInterface_getProviders");
    if (!sym) {
        const char *why = dlerror();
        set_err(err, cap, "stage=dlsym:QnnInterface_getProviders error=%s", why ? why : "null");
        return QNN_SESSION_E_LOADER;
    }
    int rc = verify_origin(sym, g_runtime_dir, "libQnnHtp.so", err, cap);
    if (rc) return rc;
    get_providers_fn get = (get_providers_fn)sym;
    const QnnInterface_t **providers = NULL;
    uint32_t count = 0;
    Qnn_ErrorHandle_t status = get(&providers, &count);
    if (status != QNN_SUCCESS || !providers) {
        set_err(err, cap, "stage=QnnInterface_getProviders qnn_status=0x%" PRIx64 " count=%u",
                (uint64_t)status, count);
        return QNN_SESSION_E_PROVIDER;
    }
    char seen[512] = "";
    size_t used = 0;
    for (uint32_t i = 0; i < count; i++) {
        const QnnInterface_t *p = providers[i];
        if (!p) continue;
        const Qnn_Version_t *core = &p->apiVersion.coreApiVersion;
        const Qnn_Version_t *be = &p->apiVersion.backendApiVersion;
        if (used < sizeof(seen)) {
            int n = snprintf(seen + used, sizeof(seen) - used, "%s[id=%u name=%s core=%u.%u.%u backend=%u.%u.%u]",
                             used ? "," : "", p->backendId, p->providerName ? p->providerName : "null",
                             core->major, core->minor, core->patch, be->major, be->minor, be->patch);
            if (n > 0) used += (size_t)n;
        }
        if (p->backendId != QNN_BACKEND_ID_HTP) continue;
        if (core->major != QNN_API_VERSION_MAJOR || core->minor != QNN_API_VERSION_MINOR) continue;
        if (be->major != QNN_HTP_API_VERSION_MAJOR || be->minor != QNN_HTP_API_VERSION_MINOR)
            continue;
        g_qnn = p->QNN_INTERFACE_VER_NAME;
        g_provider_info.provider_backend_id = p->backendId;
        g_provider_info.provider_core_major = core->major;
        g_provider_info.provider_core_minor = core->minor;
        g_provider_info.provider_core_patch = core->patch;
        g_provider_info.provider_backend_major = be->major;
        g_provider_info.provider_backend_minor = be->minor;
        g_provider_info.provider_backend_patch = be->patch;
        copy_text(g_provider_info.provider_name, sizeof(g_provider_info.provider_name),
                  p->providerName);
        if (!g_qnn.backendCreate || !g_qnn.backendFree || !g_qnn.deviceCreate ||
            !g_qnn.deviceFree || !g_qnn.contextCreateFromBinary || !g_qnn.contextFree ||
            !g_qnn.graphRetrieve || !g_qnn.graphExecute) {
            set_err(err, cap, "stage=provider HTP provider %u lacks a required function", i);
            return QNN_SESSION_E_PROVIDER;
        }
        const char *build = NULL;
        if (g_qnn.backendGetBuildId && g_qnn.backendGetBuildId(&build) == QNN_SUCCESS)
            copy_text(g_provider_info.backend_build_id, sizeof(g_provider_info.backend_build_id),
                      build);
        else
            copy_text(g_provider_info.backend_build_id, sizeof(g_provider_info.backend_build_id),
                      "unavailable");
        return QNN_SESSION_OK;
    }
    set_err(err, cap,
            "stage=provider no HTP provider with backend_id=%u core=%u.%u.x backend=%u.%u.x; "
            "observed %u: %s",
            QNN_BACKEND_ID_HTP, QNN_API_VERSION_MAJOR, QNN_API_VERSION_MINOR,
            QNN_HTP_API_VERSION_MAJOR, QNN_HTP_API_VERSION_MINOR, count, seen);
    return QNN_SESSION_E_PROVIDER;
}

static int select_system_provider(char *err, size_t cap) {
    dlerror();
    void *sym = dlsym(g_system_dso, "QnnSystemInterface_getProviders");
    if (!sym) {
        const char *why = dlerror();
        set_err(err, cap, "stage=dlsym:QnnSystemInterface_getProviders error=%s",
                why ? why : "null");
        return QNN_SESSION_E_LOADER;
    }
    int rc = verify_origin(sym, g_runtime_dir, "libQnnSystem.so", err, cap);
    if (rc) return rc;
    get_system_providers_fn get = (get_system_providers_fn)sym;
    const QnnSystemInterface_t **providers = NULL;
    uint32_t count = 0;
    Qnn_ErrorHandle_t status = get(&providers, &count);
    if (status != QNN_SUCCESS || !providers) {
        set_err(err, cap,
                "stage=QnnSystemInterface_getProviders qnn_status=0x%" PRIx64 " count=%u",
                (uint64_t)status, count);
        return QNN_SESSION_E_PROVIDER;
    }
    for (uint32_t i = 0; i < count; i++) {
        const QnnSystemInterface_t *p = providers[i];
        if (!p) continue;
        const Qnn_Version_t *v = &p->systemApiVersion;
        /* Same major and at least the header minor: the function table is
         * append-only, so every field this file reads exists. */
        if (v->major != QNN_SYSTEM_API_VERSION_MAJOR || v->minor < QNN_SYSTEM_API_VERSION_MINOR)
            continue;
        g_sys = p->QNN_SYSTEM_INTERFACE_VER_NAME;
        g_provider_info.system_api_major = v->major;
        g_provider_info.system_api_minor = v->minor;
        g_provider_info.system_api_patch = v->patch;
        if (!g_sys.systemContextCreate || !g_sys.systemContextFree ||
            (!g_sys.systemContextGetMetaData && !g_sys.systemContextGetBinaryInfo)) {
            set_err(err, cap, "stage=system_provider provider %u lacks system context functions",
                    i);
            return QNN_SESSION_E_PROVIDER;
        }
        return QNN_SESSION_OK;
    }
    set_err(err, cap, "stage=system_provider no system API %u.>=%u provider among %u",
            QNN_SYSTEM_API_VERSION_MAJOR, QNN_SYSTEM_API_VERSION_MINOR, count);
    return QNN_SESSION_E_PROVIDER;
}

static int load_runtime_locked(const char *runtime_directory, uint32_t flags, char *err,
                               size_t cap) {
    char canonical[PATH_MAX];
    if (runtime_directory[0] != '/') {
        set_err(err, cap, "stage=runtime_directory must be absolute: %s", runtime_directory);
        return QNN_SESSION_E_ARGUMENT;
    }
    if (strchr(runtime_directory, ';')) {
        set_err(err, cap, "stage=runtime_directory must not contain ';': %s", runtime_directory);
        return QNN_SESSION_E_ARGUMENT;
    }
    if (!realpath(runtime_directory, canonical)) {
        set_err(err, cap, "stage=runtime_directory realpath(%s) errno=%d", runtime_directory,
                errno);
        return QNN_SESSION_E_ARGUMENT;
    }
    if (strlen(canonical) + sizeof("/libQnnSystem.so") >= sizeof(g_runtime_dir)) {
        set_err(err, cap, "stage=runtime_directory too long");
        return QNN_SESSION_E_ARGUMENT;
    }
    if (g_loader_state == LOADER_READY || g_loader_state == LOADER_FAILED) {
        if (strcmp(canonical, g_runtime_dir) != 0) {
            set_err(err, cap,
                    "stage=runtime_directory process already bound to %s (DSOs are never "
                    "unloaded); requested %s",
                    g_runtime_dir, canonical);
            return QNN_SESSION_E_LOADER;
        }
        if (g_loader_state == LOADER_READY) return QNN_SESSION_OK;
        set_err(err, cap, "stage=loader earlier load failed permanently: %s", g_loader_failure);
        return QNN_SESSION_E_LOADER;
    }

    copy_text(g_runtime_dir, sizeof(g_runtime_dir), canonical);
    int rc = ensure_adsp_path(g_runtime_dir, flags, err, cap);
    if (rc) return rc; /* nothing mapped yet: retry allowed */

    rc = open_dso(g_runtime_dir, "libQnnHtp.so", &g_htp_dso, err, cap);
    if (rc) return rc; /* nothing mapped yet: retry allowed */
    rc = select_htp_provider(err, cap);
    if (!rc) rc = open_dso(g_runtime_dir, "libQnnSystem.so", &g_system_dso, err, cap);
    if (!rc) rc = select_system_provider(err, cap);
    if (rc) {
        /* A DSO is mapped and may have run constructors: never retry. */
        g_loader_state = LOADER_FAILED;
        copy_text(g_loader_failure, sizeof(g_loader_failure), err ? err : "unknown");
        memset(&g_qnn, 0, sizeof(g_qnn));
        memset(&g_sys, 0, sizeof(g_sys));
        return rc;
    }
    g_loader_state = LOADER_READY;
    return QNN_SESSION_OK;
}

/* ---- binary + metadata ---- */

static int read_binary(const char *path, uint64_t max_bytes, void **out, uint64_t *out_size,
                       char *err, size_t cap) {
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        set_err(err, cap, "stage=binary_open path=%s errno=%d", path, errno);
        return QNN_SESSION_E_BINARY;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        set_err(err, cap, "stage=binary_stat path=%s not a regular file", path);
        close(fd);
        return QNN_SESSION_E_BINARY;
    }
    /* max_bytes <= QNN_SESSION_LIMIT_MAX_BINARY_BYTES (1 GiB) fits size_t. */
    if (st.st_size <= 0 || (uint64_t)st.st_size > max_bytes) {
        set_err(err, cap, "stage=binary_size path=%s size=%lld limit=%" PRIu64, path,
                (long long)st.st_size, max_bytes);
        close(fd);
        return QNN_SESSION_E_BINARY;
    }
    size_t size = (size_t)st.st_size;
    unsigned char *buffer = malloc(size);
    if (!buffer) {
        set_err(err, cap, "stage=binary_alloc size=%zu", size);
        close(fd);
        return QNN_SESSION_E_ALLOC;
    }
    size_t got = 0;
    while (got < size) {
        ssize_t n = read(fd, buffer + got, size - got);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            set_err(err, cap, "stage=binary_read path=%s got=%zu expected=%zu errno=%d", path, got,
                    size, n < 0 ? errno : 0);
            free(buffer);
            close(fd);
            return QNN_SESSION_E_BINARY;
        }
        got += (size_t)n;
    }
    unsigned char extra;
    ssize_t tail;
    do tail = read(fd, &extra, 1);
    while (tail < 0 && errno == EINTR);
    close(fd);
    if (tail != 0) {
        set_err(err, cap, "stage=binary_read path=%s changed size while reading", path);
        free(buffer);
        return QNN_SESSION_E_BINARY;
    }
    *out = buffer;
    *out_size = (uint64_t)size;
    return QNN_SESSION_OK;
}

typedef struct {
    uint32_t backend_id;
    const char *build_id;
    Qnn_Version_t core;
    Qnn_Version_t backend;
    const char *soc;
    uint32_t num_graphs;
    const QnnSystemContext_GraphInfo_t *graphs;
} binary_view;

typedef struct {
    const char *name;
    uint32_t num_inputs;
    const Qnn_Tensor_t *inputs;
    uint32_t num_outputs;
    const Qnn_Tensor_t *outputs;
    uint32_t num_updateable;
} graph_view;

static int view_binary(const QnnSystemContext_BinaryInfo_t *bi, binary_view *v, char *err,
                       size_t cap) {
    switch (bi->version) {
    case QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1: {
        const QnnSystemContext_BinaryInfoV1_t *b = &bi->contextBinaryInfoV1;
        *v = (binary_view){b->backendId, b->buildId, b->coreApiVersion, b->backendApiVersion,
                           b->socVersion, b->numGraphs, b->graphs};
        return QNN_SESSION_OK;
    }
    case QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2: {
        const QnnSystemContext_BinaryInfoV2_t *b = &bi->contextBinaryInfoV2;
        *v = (binary_view){b->backendId, b->buildId, b->coreApiVersion, b->backendApiVersion,
                           b->socVersion, b->numGraphs, b->graphs};
        return QNN_SESSION_OK;
    }
    case QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_3: {
        const QnnSystemContext_BinaryInfoV3_t *b = &bi->contextBinaryInfoV3;
        *v = (binary_view){b->backendId, b->buildId, b->coreApiVersion, b->backendApiVersion,
                           b->socVersion, b->numGraphs, b->graphs};
        return QNN_SESSION_OK;
    }
    default:
        set_err(err, cap,
                "stage=metadata unsupported binary info version %u (supported 1,2,3)",
                (unsigned)bi->version);
        return QNN_SESSION_E_METADATA;
    }
}

static int view_graph(const QnnSystemContext_GraphInfo_t *gi, graph_view *v, char *err,
                      size_t cap) {
    switch (gi->version) {
    case QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1: {
        const QnnSystemContext_GraphInfoV1_t *g = &gi->graphInfoV1;
        *v = (graph_view){g->graphName, g->numGraphInputs, g->graphInputs, g->numGraphOutputs,
                          g->graphOutputs, 0};
        return QNN_SESSION_OK;
    }
    case QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_2: {
        const QnnSystemContext_GraphInfoV2_t *g = &gi->graphInfoV2;
        *v = (graph_view){g->graphName, g->numGraphInputs, g->graphInputs, g->numGraphOutputs,
                          g->graphOutputs, g->numUpdateableTensors};
        return QNN_SESSION_OK;
    }
    case QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_3: {
        const QnnSystemContext_GraphInfoV3_t *g = &gi->graphInfoV3;
        *v = (graph_view){g->graphName, g->numGraphInputs, g->graphInputs, g->numGraphOutputs,
                          g->graphOutputs, g->numUpdateableTensors};
        return QNN_SESSION_OK;
    }
    default:
        set_err(err, cap, "stage=metadata unsupported graph info version %u (supported 1,2,3)",
                (unsigned)gi->version);
        return QNN_SESSION_E_METADATA;
    }
}

/* Deep-copies one application tensor descriptor out of system-context
 * metadata. Everything referenced afterwards lives in *dst. */
static int copy_tensor(const Qnn_Tensor_t *src, int is_output, uint32_t index, owned_tensor *dst,
                       char *err, size_t cap) {
    const char *role = is_output ? "output" : "input";
    uint32_t id, rank;
    const char *name;
    Qnn_TensorType_t type;
    Qnn_TensorDataFormat_t format;
    Qnn_DataType_t data_type;
    Qnn_QuantizeParams_t quant;
    const uint32_t *dims;
    const uint8_t *dynamic = NULL;

    switch (src->version) {
    case QNN_TENSOR_VERSION_1: {
        const Qnn_TensorV1_t *t = &src->v1;
        id = t->id; name = t->name; type = t->type; format = t->dataFormat;
        data_type = t->dataType; quant = t->quantizeParams; rank = t->rank; dims = t->dimensions;
        break;
    }
    case QNN_TENSOR_VERSION_2: {
        const Qnn_TensorV2_t *t = &src->v2;
        id = t->id; name = t->name; type = t->type; format = t->dataFormat;
        data_type = t->dataType; quant = t->quantizeParams; rank = t->rank; dims = t->dimensions;
        dynamic = t->isDynamicDimensions;
        break;
    }
    default:
        set_err(err, cap, "stage=metadata %s[%u] unsupported tensor version %u (supported 1,2)",
                role, index, (unsigned)src->version);
        return QNN_SESSION_E_METADATA;
    }

    if (!name || name[0] == '\0') {
        set_err(err, cap, "stage=metadata %s[%u] has no name", role, index);
        return QNN_SESSION_E_METADATA;
    }
    size_t name_len = strnlen(name, QNN_SESSION_MAX_NAME);
    if (name_len >= QNN_SESSION_MAX_NAME) {
        set_err(err, cap, "stage=metadata %s[%u] name longer than %u bytes", role, index,
                QNN_SESSION_MAX_NAME - 1);
        return QNN_SESSION_E_METADATA;
    }
    Qnn_TensorType_t want = is_output ? QNN_TENSOR_TYPE_APP_READ : QNN_TENSOR_TYPE_APP_WRITE;
    if (type != want) {
        set_err(err, cap, "stage=metadata %s[%u] name=%s tensor type %u, required %u (APP_%s)",
                role, index, name, (unsigned)type, (unsigned)want, is_output ? "READ" : "WRITE");
        return QNN_SESSION_E_METADATA;
    }
    if (format != QNN_TENSOR_DATA_FORMAT_DENSE) {
        set_err(err, cap, "stage=metadata %s[%u] name=%s data format %u, required dense", role,
                index, name, (unsigned)format);
        return QNN_SESSION_E_METADATA;
    }
    uint32_t element_size, dtype;
    if (data_type == QNN_DATATYPE_FLOAT_16) {
        element_size = 2; dtype = QNN_SESSION_DTYPE_FLOAT16;
    } else if (data_type == QNN_DATATYPE_FLOAT_32) {
        element_size = 4; dtype = QNN_SESSION_DTYPE_FLOAT32;
    } else {
        set_err(err, cap,
                "stage=metadata %s[%u] name=%s data type 0x%x, required FLOAT_16 or FLOAT_32",
                role, index, name, (unsigned)data_type);
        return QNN_SESSION_E_METADATA;
    }
    if (quant.quantizationEncoding != QNN_QUANTIZATION_ENCODING_UNDEFINED ||
        quant.encodingDefinition == QNN_DEFINITION_DEFINED) {
        set_err(err, cap,
                "stage=metadata %s[%u] name=%s is quantized (definition=%u encoding=%u)", role,
                index, name, (unsigned)quant.encodingDefinition,
                (unsigned)quant.quantizationEncoding);
        return QNN_SESSION_E_METADATA;
    }
    if (rank == 0 || rank > QNN_SESSION_MAX_RANK || !dims) {
        set_err(err, cap, "stage=metadata %s[%u] name=%s rank %u invalid (1..%u)", role, index,
                name, rank, QNN_SESSION_MAX_RANK);
        return QNN_SESSION_E_METADATA;
    }
    uint64_t elements = 1;
    for (uint32_t d = 0; d < rank; d++) {
        if (dims[d] == 0 || (dynamic && dynamic[d])) {
            set_err(err, cap, "stage=metadata %s[%u] name=%s dimension %u is %s", role, index,
                    name, d, dims[d] == 0 ? "zero" : "dynamic");
            return QNN_SESSION_E_METADATA;
        }
        elements *= dims[d]; /* prior value < 2^32, so no uint64 overflow */
        if (elements > UINT32_MAX / element_size) {
            set_err(err, cap, "stage=metadata %s[%u] name=%s byte size exceeds uint32", role,
                    index, name);
            return QNN_SESSION_E_METADATA;
        }
    }

    memset(dst, 0, sizeof(*dst));
    memcpy(dst->desc.name, name, name_len);
    dst->desc.name[name_len] = '\0';
    dst->desc.dtype = dtype;
    dst->desc.rank = rank;
    memcpy(dst->desc.dims, dims, rank * sizeof(uint32_t));
    dst->desc.byte_size = elements * element_size;
    dst->element_size = element_size;

    Qnn_Tensor_t *t = &dst->tensor;
    t->version = src->version;
    if (src->version == QNN_TENSOR_VERSION_1) {
        Qnn_TensorV1_t *v = &t->v1;
        v->id = id; v->name = dst->desc.name; v->type = type; v->dataFormat = format;
        v->dataType = data_type;
        v->quantizeParams.encodingDefinition = quant.encodingDefinition;
        v->quantizeParams.quantizationEncoding = QNN_QUANTIZATION_ENCODING_UNDEFINED;
        v->rank = rank; v->dimensions = dst->desc.dims; v->memType = QNN_TENSORMEMTYPE_RAW;
    } else {
        Qnn_TensorV2_t *v = &t->v2;
        v->id = id; v->name = dst->desc.name; v->type = type; v->dataFormat = format;
        v->dataType = data_type;
        v->quantizeParams.encodingDefinition = quant.encodingDefinition;
        v->quantizeParams.quantizationEncoding = QNN_QUANTIZATION_ENCODING_UNDEFINED;
        v->rank = rank; v->dimensions = dst->desc.dims; v->memType = QNN_TENSORMEMTYPE_RAW;
        v->isDynamicDimensions = NULL;
        v->sparseParams.type = QNN_SPARSE_LAYOUT_UNDEFINED;
        v->isProduced = 0;
    }
    return QNN_SESSION_OK;
}

static void describe_shape(char *out, size_t cap, const qnn_session_tensor_desc *d) {
    size_t used = 0;
    int n = snprintf(out, cap, "%s %s[", d->name, d->dtype == QNN_SESSION_DTYPE_FLOAT16 ? "f16" : "f32");
    if (n > 0) used = (size_t)n;
    for (uint32_t i = 0; i < d->rank && used < cap; i++) {
        n = snprintf(out + used, cap - used, "%s%u", i ? "," : "", d->dims[i]);
        if (n > 0) used += (size_t)n;
    }
    if (used < cap) snprintf(out + used, cap - used, "]");
}

/* Reads metadata and deep-copies everything into s before the system
 * context (which owns the metadata memory) is freed. */
static int parse_metadata(qnn_session *s, void *binary, uint64_t size, char *err, size_t cap) {
    QnnSystemContext_Handle_t sys = NULL;
    Qnn_ErrorHandle_t status = g_sys.systemContextCreate(&sys);
    if (status != QNN_SUCCESS || !sys) {
        QNN_FAIL(err, cap, "systemContextCreate", status);
        return QNN_SESSION_E_QNN;
    }
    const QnnSystemContext_BinaryInfo_t *bi = NULL;
    const char *stage;
    if (g_sys.systemContextGetMetaData) {
        stage = "systemContextGetMetaData";
        s->info.metadata_api = QNN_SESSION_METADATA_API_GET_METADATA;
        status = g_sys.systemContextGetMetaData(sys, binary, size, &bi);
    } else {
        Qnn_ContextBinarySize_t info_size = 0;
        stage = "systemContextGetBinaryInfo";
        s->info.metadata_api = QNN_SESSION_METADATA_API_GET_BINARY_INFO;
        status = g_sys.systemContextGetBinaryInfo(sys, binary, size, &bi, &info_size);
    }
    int rc = QNN_SESSION_OK;
    if (status != QNN_SUCCESS || !bi) {
        QNN_FAIL(err, cap, stage, status);
        rc = QNN_SESSION_E_QNN;
        goto done;
    }
    binary_view b;
    rc = view_binary(bi, &b, err, cap);
    if (rc) goto done;
    s->info.binary_info_version = (uint32_t)bi->version;
    s->info.binary_backend_id = b.backend_id;
    s->info.binary_core_major = b.core.major;
    s->info.binary_core_minor = b.core.minor;
    s->info.binary_core_patch = b.core.patch;
    s->info.binary_backend_major = b.backend.major;
    s->info.binary_backend_minor = b.backend.minor;
    s->info.binary_backend_patch = b.backend.patch;
    copy_text(s->info.binary_build_id, sizeof(s->info.binary_build_id), b.build_id);
    copy_text(s->info.soc_version, sizeof(s->info.soc_version), b.soc);
    if (b.backend_id != QNN_BACKEND_ID_HTP) {
        set_err(err, cap, "stage=metadata binary backend_id=%u, required HTP=%u", b.backend_id,
                QNN_BACKEND_ID_HTP);
        rc = QNN_SESSION_E_METADATA;
        goto done;
    }
    if (b.core.major != s->info.provider_core_major ||
        b.core.minor > s->info.provider_core_minor ||
        b.backend.major != s->info.provider_backend_major ||
        b.backend.minor > s->info.provider_backend_minor) {
        set_err(err, cap,
                "stage=metadata binary core=%u.%u.%u backend=%u.%u.%u newer than/incompatible "
                "with provider core=%u.%u.%u backend=%u.%u.%u",
                b.core.major, b.core.minor, b.core.patch, b.backend.major, b.backend.minor,
                b.backend.patch, s->info.provider_core_major, s->info.provider_core_minor,
                s->info.provider_core_patch, s->info.provider_backend_major,
                s->info.provider_backend_minor, s->info.provider_backend_patch);
        rc = QNN_SESSION_E_METADATA;
        goto done;
    }
    if (b.num_graphs != 1 || !b.graphs) {
        set_err(err, cap, "stage=metadata binary has %u graphs, exactly 1 required", b.num_graphs);
        rc = QNN_SESSION_E_METADATA;
        goto done;
    }
    graph_view g;
    rc = view_graph(&b.graphs[0], &g, err, cap);
    if (rc) goto done;
    s->info.graph_info_version = (uint32_t)b.graphs[0].version;
    s->info.num_updateable_tensors = g.num_updateable;
    if (!g.name || strnlen(g.name, QNN_SESSION_MAX_NAME) >= QNN_SESSION_MAX_NAME ||
        g.name[0] == '\0') {
        set_err(err, cap, "stage=metadata graph name missing or longer than %u bytes",
                QNN_SESSION_MAX_NAME - 1);
        rc = QNN_SESSION_E_METADATA;
        goto done;
    }
    copy_text(s->info.graph_name, sizeof(s->info.graph_name), g.name);
    if (g.num_inputs == 0 || g.num_inputs > QNN_SESSION_MAX_TENSORS || !g.inputs ||
        g.num_outputs == 0 || g.num_outputs > QNN_SESSION_MAX_TENSORS || !g.outputs) {
        set_err(err, cap, "stage=metadata graph=%s inputs=%u outputs=%u (each 1..%u required)",
                g.name, g.num_inputs, g.num_outputs, QNN_SESSION_MAX_TENSORS);
        rc = QNN_SESSION_E_METADATA;
        goto done;
    }
    for (uint32_t i = 0; i < g.num_inputs && !rc; i++)
        rc = copy_tensor(&g.inputs[i], 0, i, &s->inputs[i], err, cap);
    for (uint32_t i = 0; i < g.num_outputs && !rc; i++)
        rc = copy_tensor(&g.outputs[i], 1, i, &s->outputs[i], err, cap);
    if (rc) goto done;
    s->input_count = g.num_inputs;
    s->output_count = g.num_outputs;
    s->info.num_inputs = g.num_inputs;
    s->info.num_outputs = g.num_outputs;

done:
    status = g_sys.systemContextFree(sys);
    if (status != QNN_SUCCESS && !rc) {
        QNN_FAIL(err, cap, "systemContextFree", status);
        rc = QNN_SESSION_E_QNN;
    }
    return rc;
}

/* ---- lifecycle ---- */

/* Requested DCVS_V3 vote per power profile (see qnn_session.h). The values
 * are requests; the HTP DCVS decides the actual clocks. sleepLatency is a
 * plain uint32 microsecond field in the 2.49 header (no range stated there);
 * 1000 us matches ONNX Runtime's QNN EP medium sleep latency. */
typedef struct {
    const char *name;
    uint32_t dcvs_enable;
    QnnHtpPerfInfrastructure_PowerMode_t power_mode;
    uint32_t sleep_latency_us;
    QnnHtpPerfInfrastructure_VoltageCorner_t corner; /* bus and core min/target/max */
} power_profile;

static const power_profile k_power_maximum = {
    "maximum", 0, QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE, 40,
    DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER};
static const power_profile k_power_balanced = {
    "balanced", 1, QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE, 1000,
    DCVS_VOLTAGE_VCORNER_NOM_PLUS};
static const power_profile k_power_low_balanced = {
    "low_balanced", 1, QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE, 1000,
    DCVS_VOLTAGE_VCORNER_NOM};

/* NULL = unspecified (no vote). Caller has validated that at most one power
 * flag is set. */
static const power_profile *select_power_profile(uint32_t flags) {
    switch (flags & QNN_SESSION_FLAG_POWER_MASK) {
    case QNN_SESSION_FLAG_HIGH_PERFORMANCE: return &k_power_maximum;
    case QNN_SESSION_FLAG_POWER_BALANCED: return &k_power_balanced;
    case QNN_SESSION_FLAG_POWER_LOW_BALANCED: return &k_power_low_balanced;
    default: return NULL;
    }
}

static int power_flag_count(uint32_t flags) {
    uint32_t p = flags & QNN_SESSION_FLAG_POWER_MASK;
    int n = 0;
    for (; p; p &= p - 1) n++;
    return n;
}

static int enable_performance(qnn_session *s, const power_profile *profile, char *err, size_t cap) {
    if (!g_qnn.deviceGetInfrastructure || !g_qnn.deviceGetPlatformInfo || !g_qnn.deviceFreePlatformInfo) {
        set_err(err, cap, "HTP performance/platform APIs unavailable"); return QNN_SESSION_E_QNN;
    }
    QnnDevice_Infrastructure_t raw = NULL;
    Qnn_ErrorHandle_t status = g_qnn.deviceGetInfrastructure(&raw);
    if (status != QNN_SUCCESS || !raw) { QNN_FAIL(err, cap, "deviceGetInfrastructure", status); return QNN_SESSION_E_QNN; }
    const QnnHtpDevice_Infrastructure_t *infra = (const QnnHtpDevice_Infrastructure_t *)raw;
    if (infra->infraType != QNN_HTP_DEVICE_INFRASTRUCTURE_TYPE_PERF ||
        !infra->perfInfra.createPowerConfigId || !infra->perfInfra.setPowerConfig || !infra->perfInfra.destroyPowerConfigId) {
        set_err(err, cap, "HTP performance infrastructure type=%u or methods unavailable", (unsigned)infra->infraType); return QNN_SESSION_E_QNN;
    }
    s->perf = infra->perfInfra;
    const QnnDevice_PlatformInfo_t *platform = NULL;
    status = g_qnn.deviceGetPlatformInfo(s->log, &platform);
    if (status != QNN_SUCCESS || !platform) { QNN_FAIL(err, cap, "deviceGetPlatformInfo", status); return QNN_SESSION_E_QNN; }
    uint32_t selected_device=0, selected_core=0, matches=0;
    if (platform->version == QNN_DEVICE_PLATFORM_INFO_VERSION_1 &&
        platform->v1.numHwDevices <= 64 && platform->v1.hwDevices) {
        fprintf(stderr, "npu_power enumeration_source=QnnDevice_getPlatformInfo devices=%u\n", platform->v1.numHwDevices);
        for (uint32_t d=0; d<platform->v1.numHwDevices; ++d) {
            const QnnDevice_HardwareDeviceInfo_t *device=&platform->v1.hwDevices[d];
            if (device->version != QNN_DEVICE_HARDWARE_DEVICE_INFO_VERSION_1) continue;
            const QnnHtpDevice_DeviceInfoExtension_t *ext=(const QnnHtpDevice_DeviceInfoExtension_t *)device->v1.deviceInfoExtension;
            fprintf(stderr,"npu_power device=%u type=%u extension_type=%u cores=%u\n",device->v1.deviceId,device->v1.deviceType,ext?(unsigned)ext->devType:UINT32_MAX,device->v1.numCores);
            if (!ext || ext->devType != QNN_HTP_DEVICE_TYPE_ON_CHIP || !device->v1.cores || device->v1.numCores>64) continue;
            for (uint32_t c=0;c<device->v1.numCores;++c) {
                const QnnDevice_CoreInfo_t *core=&device->v1.cores[c];
                if (core->version!=QNN_DEVICE_CORE_INFO_VERSION_1) continue;
                fprintf(stderr,"npu_power candidate_device=%u core=%u type=%u\n",device->v1.deviceId,core->v1.coreId,core->v1.coreType);
                if (core->v1.coreType==QNN_HTP_CORE_TYPE_NSP) {selected_device=device->v1.deviceId;selected_core=core->v1.coreId;++matches;}
            }
        }
    }
    status=g_qnn.deviceFreePlatformInfo(s->log,platform);
    if (status!=QNN_SUCCESS) {QNN_FAIL(err,cap,"deviceFreePlatformInfo",status);return QNN_SESSION_E_QNN;}
    if (matches!=1) {set_err(err,cap,"HTP performance requires one unambiguous on-chip NSP core; matches=%u",matches);return QNN_SESSION_E_QNN;}
    status=s->perf.createPowerConfigId(selected_device,selected_core,&s->power_id);
    if (status!=QNN_SUCCESS) {QNN_FAIL(err,cap,"createPowerConfigId",status);return QNN_SESSION_E_QNN;}
    s->power_owned=1;
    QnnHtpPerfInfrastructure_PowerConfig_t config={0};
    config.option=QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3;
    QnnHtpPerfInfrastructure_DcvsV3_t *v=&config.dcvsV3Config;
    v->contextId=s->power_id;v->setDcvsEnable=1;v->dcvsEnable=profile->dcvs_enable;
    v->powerMode=profile->power_mode;
    v->setSleepLatency=1;v->sleepLatency=profile->sleep_latency_us;
    v->setSleepDisable=0;v->sleepDisable=0; /* sleep stays allowed */
    v->setBusParams=1;v->busVoltageCornerMin=profile->corner;
    v->busVoltageCornerTarget=profile->corner;v->busVoltageCornerMax=profile->corner;
    v->setCoreParams=1;v->coreVoltageCornerMin=profile->corner;
    v->coreVoltageCornerTarget=profile->corner;v->coreVoltageCornerMax=profile->corner;
    const QnnHtpPerfInfrastructure_PowerConfig_t *configs[]={&config,NULL};
    status=s->perf.setPowerConfig(s->power_id,configs);
    /* Requested values as configured; not measured clocks or power. */
    fprintf(stderr,
            "npu_power profile=%s selected_device=%u selected_core=%u id=%u requested_dcvs_v3:"
            " dcvs_enable=%u power_mode=0x%x sleep_latency_us=%u sleep_disable=0"
            " bus_corner=0x%x/0x%x/0x%x core_corner=0x%x/0x%x/0x%x set_power_config_status=%" PRIu64 "\n",
            profile->name,selected_device,selected_core,s->power_id,v->dcvsEnable,(unsigned)v->powerMode,
            v->sleepLatency,(unsigned)v->busVoltageCornerMin,(unsigned)v->busVoltageCornerTarget,
            (unsigned)v->busVoltageCornerMax,(unsigned)v->coreVoltageCornerMin,
            (unsigned)v->coreVoltageCornerTarget,(unsigned)v->coreVoltageCornerMax,(uint64_t)status);
    if (status!=QNN_SUCCESS) {QNN_FAIL(err,cap,"setPowerConfig:DCVS_V3",status);return QNN_SESSION_E_QNN;}
    return QNN_SESSION_OK;
}

static int deregister_locked(qnn_session *s, char *err, size_t cap);

static int destroy_locked(qnn_session *s, char *err, size_t cap) {
    int rc = deregister_locked(s, err, cap);
    Qnn_ErrorHandle_t status;
    if (s->context) {
        status = g_qnn.contextFree(s->context, NULL);
        if (status != QNN_SUCCESS && !rc) { QNN_FAIL(err, cap, "contextFree", status); rc = QNN_SESSION_E_QNN; }
    }
    if (s->power_owned) {
        status=s->perf.destroyPowerConfigId(s->power_id);
        fprintf(stderr,"npu_power destroy_id=%u status=%" PRIu64 "\n",s->power_id,(uint64_t)status);
        if (status!=QNN_SUCCESS && !rc) {QNN_FAIL(err,cap,"destroyPowerConfigId",status);rc=QNN_SESSION_E_QNN;}
        s->power_owned=0;
    }
    if (s->device) {
        status = g_qnn.deviceFree(s->device);
        if (status != QNN_SUCCESS && !rc) { QNN_FAIL(err, cap, "deviceFree", status); rc = QNN_SESSION_E_QNN; }
    }
    if (s->backend) {
        status = g_qnn.backendFree(s->backend);
        if (status != QNN_SUCCESS && !rc) { QNN_FAIL(err, cap, "backendFree", status); rc = QNN_SESSION_E_QNN; }
    }
    if (s->log && g_qnn.logFree) {
        status = g_qnn.logFree(s->log);
        if (status != QNN_SUCCESS && !rc) { QNN_FAIL(err, cap, "logFree", status); rc = QNN_SESSION_E_QNN; }
    }
    free(s);
    return rc;
}

uint32_t qnn_session_abi_version(void) { return QNN_SESSION_ABI_VERSION; }

int qnn_session_open(const char *runtime_directory, const char *binary_path,
                     const qnn_session_options *options, qnn_session **out_session, char *err,
                     size_t cap) {
    if (err && cap) err[0] = '\0';
    if (!out_session) {
        set_err(err, cap, "stage=arguments out_session is NULL");
        return QNN_SESSION_E_ARGUMENT;
    }
    *out_session = NULL;
    if (!runtime_directory || !binary_path || !options) {
        set_err(err, cap, "stage=arguments NULL runtime_directory/binary_path/options");
        return QNN_SESSION_E_ARGUMENT;
    }
    if (options->abi_version != QNN_SESSION_ABI_VERSION || options->reserved != 0 ||
        options->profile_level > QNN_SESSION_PROFILE_DETAILED ||
        (options->flags & ~(QNN_SESSION_FLAG_KEEP_ENVIRONMENT | QNN_SESSION_FLAG_VENDOR_LOG |
                            QNN_SESSION_FLAG_POWER_MASK)) ||
        options->max_binary_bytes > QNN_SESSION_LIMIT_MAX_BINARY_BYTES) {
        set_err(err, cap,
                "stage=arguments invalid options abi=%u (want %u) profile=%u flags=0x%x "
                "max_binary_bytes=%" PRIu64,
                options->abi_version, QNN_SESSION_ABI_VERSION, options->profile_level,
                options->flags, options->max_binary_bytes);
        return QNN_SESSION_E_ARGUMENT;
    }
    if (power_flag_count(options->flags) > 1) {
        set_err(err, cap,
                "stage=arguments power profile flags 0x%x are mutually exclusive "
                "(HIGH_PERFORMANCE=0x%x BALANCED=0x%x LOW_BALANCED=0x%x; at most one)",
                options->flags & QNN_SESSION_FLAG_POWER_MASK, QNN_SESSION_FLAG_HIGH_PERFORMANCE,
                QNN_SESSION_FLAG_POWER_BALANCED, QNN_SESSION_FLAG_POWER_LOW_BALANCED);
        return QNN_SESSION_E_ARGUMENT;
    }
    const power_profile *power = select_power_profile(options->flags);
    uint64_t max_bytes = options->max_binary_bytes ? options->max_binary_bytes
                                                   : QNN_SESSION_DEFAULT_MAX_BINARY_BYTES;

    pthread_mutex_lock(&g_lock);
    void *binary = NULL;
    uint64_t binary_size = 0;
    qnn_session *s = NULL;
    Qnn_ErrorHandle_t status;
    int rc = load_runtime_locked(runtime_directory, options->flags, err, cap);
    if (rc) goto fail;
    if (options->profile_level &&
        (!g_qnn.profileCreate || !g_qnn.profileGetEvents || !g_qnn.profileGetSubEvents ||
         !g_qnn.profileGetEventData || !g_qnn.profileFree)) {
        set_err(err, cap, "stage=profile provider lacks profile functions");
        rc = QNN_SESSION_E_PROVIDER;
        goto fail;
    }
    s = calloc(1, sizeof(*s));
    if (!s) {
        set_err(err, cap, "stage=session_alloc");
        rc = QNN_SESSION_E_ALLOC;
        goto fail;
    }
    s->info = g_provider_info;
    s->info.abi_version = QNN_SESSION_ABI_VERSION;
    s->info.profile_level = options->profile_level;
    s->profile_level = options->profile_level;

    rc = read_binary(binary_path, max_bytes, &binary, &binary_size, err, cap);
    if (rc) goto fail;
    rc = parse_metadata(s, binary, binary_size, err, cap);
    if (rc) goto fail;

    if (options->flags & QNN_SESSION_FLAG_VENDOR_LOG) {
        if (!g_qnn.logCreate || !g_qnn.logFree) {
            set_err(err, cap, "stage=logCreate provider lacks log functions");
            rc = QNN_SESSION_E_PROVIDER;
            goto fail;
        }
        status = g_qnn.logCreate(vendor_log, QNN_LOG_LEVEL_WARN, &s->log);
        if (status != QNN_SUCCESS) { QNN_FAIL(err, cap, "logCreate", status); rc = QNN_SESSION_E_QNN; goto fail; }
    }
    status = g_qnn.backendCreate(s->log, NULL, &s->backend);
    if (status != QNN_SUCCESS || !s->backend) { QNN_FAIL(err, cap, "backendCreate", status); rc = QNN_SESSION_E_QNN; goto fail; }
    status = g_qnn.deviceCreate(s->log, NULL, &s->device);
    if (status != QNN_SUCCESS) { QNN_FAIL(err, cap, "deviceCreate", status); rc = QNN_SESSION_E_QNN; goto fail; }
    if (power) {
        rc=enable_performance(s,power,err,cap);if (rc) goto fail;
    } else {
        fprintf(stderr,"npu_power profile=unspecified vote=none (no power config id created)\n");
    }
    status = g_qnn.contextCreateFromBinary(s->backend, s->device, NULL, binary, binary_size,
                                           &s->context, NULL);
    if (status != QNN_SUCCESS || !s->context) { QNN_FAIL(err, cap, "contextCreateFromBinary", status); rc = QNN_SESSION_E_QNN; goto fail; }
    free(binary);
    binary = NULL;
    status = g_qnn.graphRetrieve(s->context, s->info.graph_name, &s->graph);
    if (status != QNN_SUCCESS || !s->graph) {
        char detail[QNN_SESSION_ERROR_CAPACITY];
        QNN_FAIL(detail, sizeof(detail), "graphRetrieve", status);
        set_err(err, cap, "%s graph=%s", detail, s->info.graph_name);
        rc = QNN_SESSION_E_QNN;
        goto fail;
    }
    *out_session = s;
    pthread_mutex_unlock(&g_lock);
    return QNN_SESSION_OK;

fail:
    free(binary);
    if (s) {
        /* Keep the original error; cleanup failures are secondary. */
        char ignored[64];
        destroy_locked(s, ignored, sizeof(ignored));
    }
    pthread_mutex_unlock(&g_lock);
    return rc;
}

int qnn_session_get_info(const qnn_session *s, qnn_session_info *out) {
    if (!s || !out) return QNN_SESSION_E_ARGUMENT;
    pthread_mutex_lock(&g_lock);
    *out = s->info;
    pthread_mutex_unlock(&g_lock);
    return QNN_SESSION_OK;
}

int qnn_session_get_tensor(const qnn_session *s, uint32_t is_output, uint32_t index,
                           qnn_session_tensor_desc *out) {
    if (!s || !out || is_output > 1) return QNN_SESSION_E_ARGUMENT;
    pthread_mutex_lock(&g_lock);
    int rc = QNN_SESSION_OK;
    if (index >= (is_output ? s->output_count : s->input_count))
        rc = QNN_SESSION_E_ARGUMENT;
    else
        *out = is_output ? s->outputs[index].desc : s->inputs[index].desc;
    pthread_mutex_unlock(&g_lock);
    return rc;
}

int qnn_session_is_poisoned(const qnn_session *s) {
    if (!s) return QNN_SESSION_E_ARGUMENT;
    pthread_mutex_lock(&g_lock);
    int poisoned = s->poisoned ? 1 : 0;
    pthread_mutex_unlock(&g_lock);
    return poisoned;
}

int qnn_session_last_profile(const qnn_session *s, qnn_session_profile *out) {
    if (!s || !out) return QNN_SESSION_E_ARGUMENT;
    pthread_mutex_lock(&g_lock);
    *out = s->last_profile;
    pthread_mutex_unlock(&g_lock);
    return QNN_SESSION_OK;
}

static int check_buffers(const owned_tensor *tensors, uint32_t expected, const void *const *ptrs,
                         const uint64_t *sizes, uint32_t count, const char *role, char *err,
                         size_t cap) {
    if (count != expected || (count && (!ptrs || !sizes))) {
        set_err(err, cap, "stage=buffers %s count=%u expected=%u", role, count, expected);
        return QNN_SESSION_E_BUFFER;
    }
    for (uint32_t i = 0; i < count; i++) {
        const qnn_session_tensor_desc *d = &tensors[i].desc;
        if (!ptrs[i] || sizes[i] != d->byte_size ||
            ((uintptr_t)ptrs[i] % tensors[i].element_size) != 0) {
            char shape[256];
            describe_shape(shape, sizeof(shape), d);
            set_err(err, cap,
                    "stage=buffers %s[%u] %s got ptr=%p bytes=%" PRIu64 " expected bytes=%" PRIu64
                    " alignment=%u",
                    role, i, shape, ptrs[i], sizes[i], d->byte_size, tensors[i].element_size);
            return QNN_SESSION_E_BUFFER;
        }
    }
    return QNN_SESSION_OK;
}

static void set_client_buffer(Qnn_Tensor_t *t, void *data, uint64_t size) {
    Qnn_ClientBuffer_t buffer = {data, (uint32_t)size};
    if (t->version == QNN_TENSOR_VERSION_1)
        t->v1.clientBuf = buffer;
    else
        t->v2.clientBuf = buffer;
}

static uint64_t monotonic_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static void classify_event(const QnnProfile_EventData_t *e, qnn_session_profile *p) {
    switch (e->type) {
    case QNN_PROFILE_EVENTTYPE_NODE:
        p->node_event_count++;
        if (e->value > 0) p->positive_node_event_count++;
        break;
    case QNN_PROFILE_EVENTTYPE_EXECUTE:
        if (e->unit == QNN_PROFILE_EVENTUNIT_MICROSEC) {
            p->execute_us = e->value; p->present_flags |= QNN_SESSION_PROFILE_HAS_EXECUTE_US;
        }
        break;
    case QNN_HTP_PROFILE_EVENTTYPE_GRAPH_EXECUTE_HOST_RPC_TIME_MICROSEC:
        p->host_rpc_us = e->value; p->present_flags |= QNN_SESSION_PROFILE_HAS_HOST_RPC_US;
        break;
    case QNN_HTP_PROFILE_EVENTTYPE_GRAPH_EXECUTE_HTP_RPC_TIME_MICROSEC:
        p->htp_rpc_us = e->value; p->present_flags |= QNN_SESSION_PROFILE_HAS_HTP_RPC_US;
        break;
    case QNN_HTP_PROFILE_EVENTTYPE_GRAPH_EXECUTE_ACCEL_TIME_CYCLE:
        p->accel_cycles = e->value; p->present_flags |= QNN_SESSION_PROFILE_HAS_ACCEL_CYCLES;
        break;
    case QNN_HTP_PROFILE_EVENTTYPE_GRAPH_EXECUTE_ACCEL_TIME_MICROSEC:
        p->accel_us = e->value; p->present_flags |= QNN_SESSION_PROFILE_HAS_ACCEL_US;
        break;
    case QNN_HTP_PROFILE_EVENTTYPE_GRAPH_NUMBER_OF_HVX_THREADS:
        p->hvx_threads = e->value > UINT32_MAX ? UINT32_MAX : (uint32_t)e->value;
        p->present_flags |= QNN_SESSION_PROFILE_HAS_HVX_THREADS;
        break;
    default:
        break;
    }
}

static int walk_events(const QnnProfile_EventId_t *ids, uint32_t count, uint32_t depth,
                       qnn_session_profile *p, char *err, size_t cap) {
    for (uint32_t i = 0; i < count; i++) {
        if (p->event_count >= PROFILE_MAX_EVENTS) {
            set_err(err, cap, "stage=profile more than %u events", PROFILE_MAX_EVENTS);
            return QNN_SESSION_E_PROFILE;
        }
        QnnProfile_EventData_t data = QNN_PROFILE_EVENT_DATA_INIT;
        Qnn_ErrorHandle_t status = g_qnn.profileGetEventData(ids[i], &data);
        if (status != QNN_SUCCESS) { QNN_FAIL(err, cap, "profileGetEventData", status); return QNN_SESSION_E_PROFILE; }
        p->event_count++;
        classify_event(&data, p);
        if (depth + 1 >= PROFILE_MAX_DEPTH) continue;
        const QnnProfile_EventId_t *subs = NULL;
        uint32_t n = 0;
        status = g_qnn.profileGetSubEvents(ids[i], &subs, &n);
        if (status != QNN_SUCCESS) { QNN_FAIL(err, cap, "profileGetSubEvents", status); return QNN_SESSION_E_PROFILE; }
        if (n && subs) {
            int rc = walk_events(subs, n, depth + 1, p, err, cap);
            if (rc) return rc;
        }
    }
    return QNN_SESSION_OK;
}

/* Runs the graph on the bound exec_inputs/exec_outputs; g_lock held, session
 * not poisoned. Any vendor or profile failure poisons it. */
static int run_locked(qnn_session *s, char *err, size_t cap) {
    int rc = QNN_SESSION_OK;
    qnn_session_profile profile;
    memset(&profile, 0, sizeof(profile));
    profile.execute_count = s->last_profile.execute_count;
    Qnn_ProfileHandle_t handle = NULL;
    Qnn_ErrorHandle_t status;
    if (s->profile_level) {
        /* Fresh handle per execute so every event read belongs to this run. */
        QnnProfile_Level_t level = s->profile_level == QNN_SESSION_PROFILE_DETAILED
                                       ? QNN_PROFILE_LEVEL_DETAILED
                                       : QNN_PROFILE_LEVEL_BASIC;
        status = g_qnn.profileCreate(s->backend, level, &handle);
        if (status != QNN_SUCCESS || !handle) {
            QNN_FAIL(err, cap, "profileCreate", status);
            rc = QNN_SESSION_E_PROFILE;
            s->poisoned = 1;
            return rc;
        }
    }
    uint64_t start = monotonic_ns();
    status = g_qnn.graphExecute(s->graph, s->exec_inputs, s->input_count, s->exec_outputs,
                                s->output_count, handle, NULL);
    profile.wall_ns = monotonic_ns() - start;
    if (status != QNN_SUCCESS) {
        char detail[QNN_SESSION_ERROR_CAPACITY];
        QNN_FAIL(detail, sizeof(detail), "graphExecute", status);
        set_err(err, cap, "%s graph=%s", detail, s->info.graph_name);
        rc = QNN_SESSION_E_QNN;
    } else if (handle) {
        const QnnProfile_EventId_t *ids = NULL;
        uint32_t n = 0;
        status = g_qnn.profileGetEvents(handle, &ids, &n);
        if (status != QNN_SUCCESS) {
            QNN_FAIL(err, cap, "profileGetEvents", status);
            rc = QNN_SESSION_E_PROFILE;
        } else {
            rc = (n && ids) ? walk_events(ids, n, 0, &profile, err, cap) : QNN_SESSION_OK;
            if (!rc) profile.events_read = 1;
        }
    }
    if (handle) {
        status = g_qnn.profileFree(handle);
        if (status != QNN_SUCCESS && !rc) {
            QNN_FAIL(err, cap, "profileFree", status);
            rc = QNN_SESSION_E_PROFILE;
        }
    }
    if (rc) {
        s->poisoned = 1;
        memset(&profile, 0, sizeof(profile));
        profile.execute_count = s->last_profile.execute_count;
    } else {
        profile.execute_count++;
    }
    s->last_profile = profile;
    return rc;
}

int qnn_session_execute(qnn_session *s, const void *const *inputs, const uint64_t *input_sizes,
                        uint32_t input_count, void *const *outputs, const uint64_t *output_sizes,
                        uint32_t output_count, char *err, size_t cap) {
    if (err && cap) err[0] = '\0';
    if (!s) {
        set_err(err, cap, "stage=arguments session is NULL");
        return QNN_SESSION_E_ARGUMENT;
    }
    pthread_mutex_lock(&g_lock);
    int rc;
    if (s->poisoned) {
        set_err(err, cap, "stage=execute session poisoned by an earlier failure");
        rc = QNN_SESSION_E_POISONED;
        goto out;
    }
    rc = check_buffers(s->inputs, s->input_count, inputs, input_sizes, input_count, "input", err,
                       cap);
    if (!rc)
        rc = check_buffers(s->outputs, s->output_count, (const void *const *)outputs, output_sizes,
                           output_count, "output", err, cap);
    if (rc) goto out; /* contract error: vendor state untouched, not poisoned */

    for (uint32_t i = 0; i < s->input_count; i++) {
        s->exec_inputs[i] = s->inputs[i].tensor;
        set_client_buffer(&s->exec_inputs[i], (void *)(uintptr_t)inputs[i], input_sizes[i]);
    }
    for (uint32_t i = 0; i < s->output_count; i++) {
        s->exec_outputs[i] = s->outputs[i].tensor;
        set_client_buffer(&s->exec_outputs[i], outputs[i], output_sizes[i]);
    }
    rc = run_locked(s, err, cap);
out:
    pthread_mutex_unlock(&g_lock);
    return rc;
}

/* ---- registered shared buffers (zero copy, since 0.268) ---- */

static Qnn_DataType_t tensor_data_type(const Qnn_Tensor_t *t) {
    return t->version == QNN_TENSOR_VERSION_1 ? t->v1.dataType : t->v2.dataType;
}

static void set_mem_handle(Qnn_Tensor_t *t, Qnn_MemHandle_t handle) {
    if (t->version == QNN_TENSOR_VERSION_1) {
        t->v1.memType = QNN_TENSORMEMTYPE_MEMHANDLE;
        t->v1.memHandle = handle;
    } else {
        t->v2.memType = QNN_TENSORMEMTYPE_MEMHANDLE;
        t->v2.memHandle = handle;
    }
}

int qnn_session_register(qnn_session *s, uint32_t is_output, uint32_t index, int32_t fd,
                         uint64_t total, uint64_t offset, uint32_t *out_id, char *err,
                         size_t cap) {
    if (err && cap) err[0] = '\0';
    if (!s || !out_id || is_output > 1 || fd < 0) {
        set_err(err, cap, "stage=register bad argument session=%p id=%p is_output=%u fd=%d",
                (void *)s, (void *)out_id, is_output, (int)fd);
        return QNN_SESSION_E_ARGUMENT;
    }
    pthread_mutex_lock(&g_lock);
    int rc = QNN_SESSION_OK;
    uint32_t count = is_output ? s->output_count : s->input_count;
    const owned_tensor *t = NULL;
    if (index < count) t = is_output ? &s->outputs[index] : &s->inputs[index];
    if (s->poisoned) {
        set_err(err, cap, "stage=register session poisoned by an earlier failure");
        rc = QNN_SESSION_E_POISONED;
    } else if (index >= count) {
        set_err(err, cap, "stage=register %s[%u] outside %u tensors", is_output ? "output" : "input",
                index, count);
        rc = QNN_SESSION_E_ARGUMENT;
    } else if (s->mem_count >= QNN_SESSION_MAX_MEM) {
        set_err(err, cap, "stage=register more than %u registered buffers", QNN_SESSION_MAX_MEM);
        rc = QNN_SESSION_E_BUFFER;
    } else if (offset % t->element_size || offset > total || t->desc.byte_size > total - offset) {
        set_err(err, cap,
                "stage=register %s offset=%" PRIu64 " bytes=%" PRIu64 " total=%" PRIu64
                " alignment=%u",
                t->desc.name, offset, t->desc.byte_size, total, t->element_size);
        rc = QNN_SESSION_E_BUFFER;
    } else if (!g_qnn.memRegister || !g_qnn.memDeRegister) {
        set_err(err, cap, "stage=register HTP provider lacks memRegister/memDeRegister");
        rc = QNN_SESSION_E_PROVIDER;
    } else {
        QnnMemHtp_Descriptor_t htp;
        memset(&htp, 0, sizeof(htp));
        htp.type = QNN_HTP_MEM_SHARED_BUFFER;
        htp.size = total;
        htp.sharedBufferConfig.fd = fd;
        htp.sharedBufferConfig.offset = offset;
        Qnn_MemDescriptor_t desc = QNN_MEM_DESCRIPTOR_INIT;
        desc.memShape.numDim = t->desc.rank;
        desc.memShape.dimSize = (uint32_t *)t->desc.dims;
        desc.memShape.shapeConfig = NULL;
        desc.dataType = tensor_data_type(&t->tensor);
        desc.memType = QNN_MEM_TYPE_CUSTOM;
        desc.customInfo = &htp;
        Qnn_MemHandle_t handle = NULL;
        Qnn_ErrorHandle_t status = g_qnn.memRegister(s->context, &desc, 1, &handle);
        if (status != QNN_SUCCESS || !handle) {
            char detail[QNN_SESSION_ERROR_CAPACITY];
            QNN_FAIL(detail, sizeof(detail), "memRegister", status);
            set_err(err, cap, "%s tensor=%s fd=%d offset=%" PRIu64 " total=%" PRIu64, detail,
                    t->desc.name, (int)fd, offset, total);
            rc = QNN_SESSION_E_QNN;
        } else {
            *out_id = s->mem_count;
            s->mem[s->mem_count] = handle;
            s->mem_is_output[s->mem_count] = is_output;
            s->mem_index[s->mem_count] = index;
            s->mem_count++;
        }
    }
    pthread_mutex_unlock(&g_lock);
    return rc;
}

/* g_lock held. Deregisters all handles even on a poisoned session. */
static int deregister_locked(qnn_session *s, char *err, size_t cap) {
    if (!s->mem_count) return QNN_SESSION_OK;
    int rc = QNN_SESSION_OK;
    Qnn_ErrorHandle_t status = g_qnn.memDeRegister ? g_qnn.memDeRegister(s->mem, s->mem_count)
                                                   : QNN_COMMON_ERROR_NOT_SUPPORTED;
    if (status != QNN_SUCCESS) {
        QNN_FAIL(err, cap, "memDeRegister", status);
        rc = QNN_SESSION_E_QNN;
    }
    memset(s->mem, 0, sizeof(s->mem));
    s->mem_count = 0;
    return rc;
}

int qnn_session_deregister_all(qnn_session *s, char *err, size_t cap) {
    if (err && cap) err[0] = '\0';
    if (!s) return QNN_SESSION_E_ARGUMENT;
    pthread_mutex_lock(&g_lock);
    int rc = deregister_locked(s, err, cap);
    pthread_mutex_unlock(&g_lock);
    return rc;
}

int qnn_session_execute_registered(qnn_session *s, const uint32_t *input_ids,
                                   uint32_t input_count, const uint32_t *output_ids,
                                   uint32_t output_count, char *err, size_t cap) {
    if (err && cap) err[0] = '\0';
    if (!s) {
        set_err(err, cap, "stage=arguments session is NULL");
        return QNN_SESSION_E_ARGUMENT;
    }
    pthread_mutex_lock(&g_lock);
    int rc = QNN_SESSION_OK;
    if (s->poisoned) {
        set_err(err, cap, "stage=execute session poisoned by an earlier failure");
        rc = QNN_SESSION_E_POISONED;
        goto out;
    }
    if (input_count != s->input_count || output_count != s->output_count ||
        (input_count && !input_ids) || (output_count && !output_ids)) {
        set_err(err, cap, "stage=buffers registered counts %u/%u expected %u/%u", input_count,
                output_count, s->input_count, s->output_count);
        rc = QNN_SESSION_E_BUFFER;
        goto out;
    }
    for (uint32_t role = 0; role < 2; role++) {
        const uint32_t *ids = role ? output_ids : input_ids;
        uint32_t count = role ? output_count : input_count;
        for (uint32_t i = 0; i < count; i++) {
            uint32_t id = ids[i];
            if (id >= s->mem_count || s->mem_is_output[id] != role || s->mem_index[id] != i) {
                set_err(err, cap, "stage=buffers %s[%u] id %u is not registered for it",
                        role ? "output" : "input", i, id);
                rc = QNN_SESSION_E_BUFFER;
                goto out; /* contract error: not poisoned */
            }
        }
    }
    for (uint32_t i = 0; i < s->input_count; i++) {
        s->exec_inputs[i] = s->inputs[i].tensor;
        set_mem_handle(&s->exec_inputs[i], s->mem[input_ids[i]]);
    }
    for (uint32_t i = 0; i < s->output_count; i++) {
        s->exec_outputs[i] = s->outputs[i].tensor;
        set_mem_handle(&s->exec_outputs[i], s->mem[output_ids[i]]);
    }
    rc = run_locked(s, err, cap);
out:
    pthread_mutex_unlock(&g_lock);
    return rc;
}

int qnn_session_close(qnn_session *s, char *err, size_t cap) {
    if (err && cap) err[0] = '\0';
    if (!s) return QNN_SESSION_OK;
    pthread_mutex_lock(&g_lock);
    int rc = destroy_locked(s, err, cap);
    pthread_mutex_unlock(&g_lock);
    return rc;
}
