/*
 * MF Player QNN HTP session interface.
 *
 * This header uses only standard C types. It never exposes Qualcomm
 * structures; qnn_session.c is the only translation unit that includes the
 * QNN SDK headers. The Rust side (qnn.rs) mirrors exactly these structs.
 *
 * Threading: every public entry point takes one process-wide mutex inside the
 * shim. Callers (qnn.rs) additionally serialise through their own mutex.
 * A qnn_session must not be used concurrently from two threads.
 *
 * Return codes: QNN_SESSION_OK (0) or a negative QNN_SESSION_E_* value. When
 * an `err` buffer is supplied, a NUL-terminated message naming the failing
 * stage, QNN status and observed versions/shapes is written to it.
 */
#ifndef SMOOTH_QNN_SESSION_H
#define SMOOTH_QNN_SESSION_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QNN_SESSION_ABI_VERSION 1u

/* Bounds. Metadata exceeding these is rejected, never truncated. */
#define QNN_SESSION_MAX_TENSORS 16u
#define QNN_SESSION_MAX_RANK 8u
#define QNN_SESSION_MAX_NAME 128u /* bytes including NUL */
#define QNN_SESSION_ERROR_CAPACITY 1024u
#define QNN_SESSION_MAX_MEM 64u /* registered shared buffers per session */
#define QNN_SESSION_DEFAULT_MAX_BINARY_BYTES (256ull * 1024ull * 1024ull)
#define QNN_SESSION_LIMIT_MAX_BINARY_BYTES (1024ull * 1024ull * 1024ull)

/* Layout sizes of the structs below (checked by _Static_assert in the shim
 * and by const assertions in qnn.rs). */
#define QNN_SESSION_OPTIONS_SIZE 24u
#define QNN_SESSION_TENSOR_DESC_SIZE 176u
#define QNN_SESSION_INFO_SIZE 616u
#define QNN_SESSION_PROFILE_SIZE 80u

/* Return codes. */
#define QNN_SESSION_OK 0
#define QNN_SESSION_E_ARGUMENT (-1)  /* bad pointer/option/path */
#define QNN_SESSION_E_LOADER (-2)    /* dlopen/dlsym/environment */
#define QNN_SESSION_E_PROVIDER (-3)  /* no exact HTP/system provider */
#define QNN_SESSION_E_BINARY (-4)    /* file read/size bound */
#define QNN_SESSION_E_METADATA (-5)  /* unsupported/invalid metadata */
#define QNN_SESSION_E_QNN (-6)       /* a QNN call returned an error */
#define QNN_SESSION_E_POISONED (-7)  /* earlier execute failure */
#define QNN_SESSION_E_BUFFER (-8)    /* buffer count/size/alignment contract */
#define QNN_SESSION_E_PROFILE (-9)   /* profile create/read/free failure */
#define QNN_SESSION_E_ALLOC (-10)

/* Tensor element types exposed to the application. */
#define QNN_SESSION_DTYPE_FLOAT16 1u
#define QNN_SESSION_DTYPE_FLOAT32 2u

/* Profile levels (mapped to QNN_PROFILE_LEVEL_BASIC/DETAILED). */
#define QNN_SESSION_PROFILE_OFF 0u
#define QNN_SESSION_PROFILE_BASIC 1u
#define QNN_SESSION_PROFILE_DETAILED 2u

/* Option flags. */
/* Never modify ADSP_LIBRARY_PATH; fail if it does not already list the
 * runtime directory. */
#define QNN_SESSION_FLAG_KEEP_ENVIRONMENT 0x1u
/* Create a QNN log handle that writes vendor messages to stderr. */
#define QNN_SESSION_FLAG_VENDOR_LOG 0x2u
/* HTP power profiles: at most ONE of the three flags below may be set (more
 * than one is rejected with E_ARGUMENT). None set = unspecified: no power
 * config id is created and no vote is cast. Each profile is a scoped DCVS_V3
 * vote on the enumerated on-chip NSP core, destroyed before device teardown.
 * Values are requests to the HTP DCVS; nothing here measures clocks/power.
 *   HIGH_PERFORMANCE (maximum): dcvsEnable=0, bus/core corners MAX,
 *                               PERFORMANCE_MODE, sleep latency 40 us.
 *   BALANCED:                   dcvsEnable=1, bus/core corners NOM_PLUS,
 *                               PERFORMANCE_MODE, sleep latency 1000 us.
 *   LOW_BALANCED:               dcvsEnable=1, bus/core corners NOM,
 *                               PERFORMANCE_MODE, sleep latency 1000 us.
 * Sleep is never disabled and no RPC polling is configured. */
#define QNN_SESSION_FLAG_HIGH_PERFORMANCE 0x4u
#define QNN_SESSION_FLAG_POWER_BALANCED 0x8u
#define QNN_SESSION_FLAG_POWER_LOW_BALANCED 0x10u
#define QNN_SESSION_FLAG_POWER_MASK                                              \
    (QNN_SESSION_FLAG_HIGH_PERFORMANCE | QNN_SESSION_FLAG_POWER_BALANCED |       \
     QNN_SESSION_FLAG_POWER_LOW_BALANCED)

/* metadata_api values in qnn_session_info. */
#define QNN_SESSION_METADATA_API_GET_METADATA 1u
#define QNN_SESSION_METADATA_API_GET_BINARY_INFO 2u

/* present_flags bits in qnn_session_profile. */
#define QNN_SESSION_PROFILE_HAS_HOST_RPC_US 0x01u
#define QNN_SESSION_PROFILE_HAS_HTP_RPC_US 0x02u
#define QNN_SESSION_PROFILE_HAS_ACCEL_US 0x04u
#define QNN_SESSION_PROFILE_HAS_ACCEL_CYCLES 0x08u
#define QNN_SESSION_PROFILE_HAS_EXECUTE_US 0x10u
#define QNN_SESSION_PROFILE_HAS_HVX_THREADS 0x20u

typedef struct qnn_session qnn_session;

typedef struct {
    uint32_t abi_version;      /* must be QNN_SESSION_ABI_VERSION */
    uint32_t profile_level;    /* QNN_SESSION_PROFILE_* */
    uint32_t flags;            /* QNN_SESSION_FLAG_*; <= 1 power profile bit */
    uint32_t reserved;         /* must be 0 */
    uint64_t max_binary_bytes; /* 0 = default; <= LIMIT */
} qnn_session_options;

typedef struct {
    char name[QNN_SESSION_MAX_NAME]; /* NUL-terminated */
    uint32_t dtype;                  /* QNN_SESSION_DTYPE_* */
    uint32_t rank;                   /* 1..QNN_SESSION_MAX_RANK */
    uint32_t dims[QNN_SESSION_MAX_RANK]; /* positive; unused entries 0 */
    uint64_t byte_size;              /* product(dims) * element size */
} qnn_session_tensor_desc;

typedef struct {
    uint32_t abi_version;
    uint32_t provider_backend_id;
    uint32_t provider_core_major, provider_core_minor, provider_core_patch;
    uint32_t provider_backend_major, provider_backend_minor, provider_backend_patch;
    uint32_t system_api_major, system_api_minor, system_api_patch;
    uint32_t metadata_api;
    uint32_t binary_info_version;
    uint32_t graph_info_version;
    uint32_t binary_backend_id;
    uint32_t binary_core_major, binary_core_minor, binary_core_patch;
    uint32_t binary_backend_major, binary_backend_minor, binary_backend_patch;
    uint32_t num_inputs;
    uint32_t num_outputs;
    uint32_t profile_level;
    uint32_t num_updateable_tensors;
    uint32_t reserved;
    char provider_name[64];
    char backend_build_id[128];
    char binary_build_id[128];
    char soc_version[64];
    char graph_name[QNN_SESSION_MAX_NAME];
} qnn_session_info;

/* Evidence from the most recent execute. events_read is 1 only when the
 * QNN profile events of that execute were actually read; all event-derived
 * fields are 0 otherwise. wall_ns is measured around graphExecute always. */
typedef struct {
    uint32_t events_read;
    uint32_t present_flags;
    uint32_t event_count;
    uint32_t node_event_count;
    uint32_t positive_node_event_count;
    uint32_t hvx_threads;
    uint64_t wall_ns;
    uint64_t execute_count; /* successful executes on this session */
    uint64_t host_rpc_us;   /* HTP event 3001 */
    uint64_t htp_rpc_us;    /* HTP event 3002 */
    uint64_t accel_us;      /* HTP event 3004 */
    uint64_t accel_cycles;  /* HTP event 3003 */
    uint64_t execute_us;    /* generic QNN_PROFILE_EVENTTYPE_EXECUTE (400) */
} qnn_session_profile;

uint32_t qnn_session_abi_version(void);

/* runtime_directory: absolute directory containing libQnnHtp.so,
 * libQnnSystem.so and the matching V81 stub/skel. The first successful load
 * binds the process to that directory; DSOs are never unloaded. */
int qnn_session_open(const char *runtime_directory, const char *binary_path,
                     const qnn_session_options *options, qnn_session **out_session,
                     char *err, size_t err_capacity);

int qnn_session_get_info(const qnn_session *session, qnn_session_info *out_info);

/* is_output: 0 for inputs, 1 for outputs. */
int qnn_session_get_tensor(const qnn_session *session, uint32_t is_output, uint32_t index,
                           qnn_session_tensor_desc *out_desc);

/* Buffers are ordered exactly as reported by qnn_session_get_tensor and must
 * have byte sizes equal to byte_size and be aligned to the element size.
 * Contract errors (E_BUFFER/E_ARGUMENT) leave the session usable; any vendor
 * or profile failure poisons it permanently (E_POISONED afterwards). */
int qnn_session_execute(qnn_session *session, const void *const *inputs,
                        const uint64_t *input_sizes, uint32_t input_count,
                        void *const *outputs, const uint64_t *output_sizes,
                        uint32_t output_count, char *err, size_t err_capacity);

/* Zero-copy binding (since 0.268). Registers bytes [offset, offset + byte_size)
 * of the FastRPC shared buffer `fd` (`total` bytes, from rpcmem) for tensor
 * (is_output, index) as an HTP shared buffer (QNN_MEM_TYPE_CUSTOM with
 * QNN_HTP_MEM_SHARED_BUFFER) and writes a session-local id for
 * qnn_session_execute_registered. offset must be aligned to the element size.
 * QNN_MEM_TYPE_DMA_BUF is never used (unsupported by the HTP backend). A
 * failure leaves the session usable and not poisoned. */
int qnn_session_register(qnn_session *session, uint32_t is_output, uint32_t index, int32_t fd,
                         uint64_t total, uint64_t offset, uint32_t *out_id, char *err,
                         size_t err_capacity);

/* Deregisters every registered buffer, also on a poisoned session; close
 * does the same for any left. Call it before the buffers are freed. */
int qnn_session_deregister_all(qnn_session *session, char *err, size_t err_capacity);

/* As qnn_session_execute, with every tensor bound to registered memory: one id
 * per tensor, ordered as qnn_session_get_tensor, each registered for exactly
 * that tensor. The caller keeps the buffers' contents stable for the call. */
int qnn_session_execute_registered(qnn_session *session, const uint32_t *input_ids,
                                   uint32_t input_count, const uint32_t *output_ids,
                                   uint32_t output_count, char *err, size_t err_capacity);

int qnn_session_last_profile(const qnn_session *session, qnn_session_profile *out_profile);

/* 1 if poisoned, 0 if usable, negative on bad argument. */
int qnn_session_is_poisoned(const qnn_session *session);

/* Frees context, device, backend and log in that order, then the session
 * memory. Always frees; returns the first failing status. NULL is a no-op. */
int qnn_session_close(qnn_session *session, char *err, size_t err_capacity);

#ifdef __cplusplus
}
#endif

#endif /* SMOOTH_QNN_SESSION_H */
