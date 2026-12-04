/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. */

#ifndef FI_XPU_DEVICE_EFA_H
#define FI_XPU_DEVICE_EFA_H

/*
 * EFA provider - XPU device-side implementation, included by fi_xpu_device.h,
 * which dispatches on prov_id.
 *
 * The host export calls fill in the endpoint, CQ and counter handles below
 * and copy them to device memory. The structs are defined only so the
 * functions inline; consumers MUST treat handles as opaque and call only the
 * fi_xpu_* dispatch functions.
 *
 * The peer and MR descriptor are values, not handles: the host gets each with
 * an fi_*() call and copies it to the device, and the kernel passes it to the
 * data transfer calls. Their sizes are fi_xpu_ctx_query()'s av_addr_size and
 * mr_desc_size.
 */

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <rdma/fi_xpu.h>
#include <rdma/fi_eq.h>
#include "fi_efa_io_defs.h"

/*
 * This header is included by fi_xpu_device.h which defines FI_XPU_FUNC.
 * Provide fallback for standalone compilation.
 */
#ifndef FI_XPU_FUNC
#define FI_XPU_FUNC static inline
#endif

/*
 * EFA is deployed on x86_64 and aarch64, and its device path is written for
 * CUDA and HIP. A SYCL device compile defines the host architecture macros
 * too and would build the host stand-ins for the fences and atomics, which
 * are wrong on the device, so it leaves the device path out.
 */
#if (defined(__x86_64__) || defined(__aarch64__)) && \
    !defined(__SYCL_DEVICE_ONLY__)
#define FI_XPU_HAVE_EFA 1
#endif

#ifdef FI_XPU_HAVE_EFA
/*
 * Device intrinsics
 *
 * Posting cursors are shared by every poster, so they use device-scope
 * atomics; descriptors and doorbells the NIC reads are published with
 * system-scope fences. EFA_XPU_LOAD is volatile, not atomic: the cursors are
 * aligned 32-bit words that cannot tear, and volatile keeps spin loops
 * re-reading memory.
 *
 * The subgroup leader is the lowest active lane, not lane 0, so the partial
 * last subgroup of a work group still has a leader.
 */
#if defined(__CUDACC__)
  #define EFA_XPU_DEVICE_COMPILE 1
  #define EFA_XPU_FENCE_SYSTEM() __threadfence_system()
  #define EFA_XPU_FENCE_DEVICE() __threadfence()
  #define EFA_XPU_FENCE_BLOCK()  __threadfence_block()
  #define EFA_XPU_ATOMIC_CAS(ptr, exp, des) \
	atomicCAS((unsigned int *)(ptr), (exp), (des))
  #define EFA_XPU_ATOMIC_EXCH(ptr, val) \
	atomicExch((unsigned int *)(ptr), (val))
  #define EFA_XPU_ATOMIC_CAS_BLOCK(ptr, exp, des) \
	atomicCAS_block((unsigned int *)(ptr), (exp), (des))
  #define EFA_XPU_ATOMIC_EXCH_BLOCK(ptr, val) \
	atomicExch_block((unsigned int *)(ptr), (val))
  #define EFA_XPU_ATOMIC_ADD(ptr, val) \
	atomicAdd((unsigned int *)(ptr), (val))
  #define EFA_XPU_ATOMIC_ADD64(ptr, val) \
	atomicAdd((unsigned long long *)(ptr), (unsigned long long)(val))
  #define EFA_XPU_ATOMIC_MIN(ptr, val) \
	atomicMin((unsigned int *)(ptr), (val))
  #define EFA_XPU_LOAD(ptr)	(*(volatile unsigned int *)(ptr))
  #define EFA_XPU_STORE(ptr, val)	(*(volatile unsigned int *)(ptr) = (val))
  #define EFA_XPU_LOAD64(ptr)	(*(volatile unsigned long long *)(ptr))
  #define EFA_XPU_THREAD_RANK() \
	(threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z))
  #define EFA_XPU_SUBGROUP_MASK()		__activemask()
  #define EFA_XPU_SUBGROUP_LEADER_LANE(mask) \
	(__ffs((unsigned int)(mask)) - 1)
  #define EFA_XPU_SUBGROUP_LANE()		(EFA_XPU_THREAD_RANK() & \
						 (warpSize - 1))
  #define EFA_XPU_SUBGROUP_POPC(mask) \
	__popcll((unsigned long long)(mask))
  #define EFA_XPU_SUBGROUP_SYNC(mask)		__syncwarp((unsigned int)(mask))
  #define EFA_XPU_SUBGROUP_BCAST(mask, val, lane) \
	__shfl_sync((unsigned int)(mask), (val), (lane))
  #define EFA_XPU_SUBGROUP_BALLOT(mask, pred) \
	__ballot_sync((unsigned int)(mask), (pred))
  #define EFA_XPU_WORK_GROUP_SYNC()		__syncthreads()
  #define EFA_XPU_WORK_GROUP_SIZE() \
	(blockDim.x * blockDim.y * blockDim.z)
  #define EFA_XPU_SHARED			__shared__
#elif defined(__HIPCC__)
  /*
   * The functions below are __device__ in the host pass too (FI_XPU_FUNC),
   * and hipcc, unlike nvcc, does not include the runtime header that
   * declares the intrinsics.
   */
  #include <hip/hip_runtime.h>
  /*
   * A wavefront runs in lockstep, so a wave barrier only has to stop the
   * compiler from moving memory operations across it.
   */
  #define EFA_XPU_DEVICE_COMPILE 1
  #define EFA_XPU_FENCE_SYSTEM() __threadfence_system()
  #define EFA_XPU_FENCE_DEVICE() __threadfence()
  #define EFA_XPU_FENCE_BLOCK()  __threadfence_block()
  #define EFA_XPU_ATOMIC_CAS(ptr, exp, des) \
	atomicCAS((unsigned int *)(ptr), (exp), (des))
  #define EFA_XPU_ATOMIC_EXCH(ptr, val) \
	atomicExch((unsigned int *)(ptr), (val))
  #define EFA_XPU_ATOMIC_CAS_BLOCK(ptr, exp, des) \
	atomicCAS_block((unsigned int *)(ptr), (exp), (des))
  #define EFA_XPU_ATOMIC_EXCH_BLOCK(ptr, val) \
	atomicExch_block((unsigned int *)(ptr), (val))
  #define EFA_XPU_ATOMIC_ADD(ptr, val) \
	atomicAdd((unsigned int *)(ptr), (val))
  #define EFA_XPU_ATOMIC_ADD64(ptr, val) \
	atomicAdd((unsigned long long *)(ptr), (unsigned long long)(val))
  #define EFA_XPU_ATOMIC_MIN(ptr, val) \
	atomicMin((unsigned int *)(ptr), (val))
  #define EFA_XPU_LOAD(ptr)	(*(volatile unsigned int *)(ptr))
  #define EFA_XPU_STORE(ptr, val)	(*(volatile unsigned int *)(ptr) = (val))
  #define EFA_XPU_LOAD64(ptr)	(*(volatile unsigned long long *)(ptr))
  #define EFA_XPU_THREAD_RANK() \
	(threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z))
  /*
   * Active lanes, as CUDA's __activemask(). HIP declares __activemask() only
   * from ROCm 7 or with HIP_ENABLE_WARP_SYNC_BUILTINS, as this same ballot.
   */
  #define EFA_XPU_SUBGROUP_MASK()		__ballot(1)
  #define EFA_XPU_SUBGROUP_LEADER_LANE(mask)	(__ffsll((unsigned long long) \
							 (mask)) - 1)
  #define EFA_XPU_SUBGROUP_LANE()		__lane_id()
  #define EFA_XPU_SUBGROUP_POPC(mask) \
	__popcll((unsigned long long)(mask))
  #define EFA_XPU_SUBGROUP_SYNC(mask) \
	do { (void)(mask); __builtin_amdgcn_wave_barrier(); } while (0)
  #define EFA_XPU_SUBGROUP_BCAST(mask, val, lane) \
	((void)(mask), __shfl((val), (lane)))
  #define EFA_XPU_SUBGROUP_BALLOT(mask, pred) \
	((unsigned long long)(mask) & __ballot(pred))
  #define EFA_XPU_WORK_GROUP_SYNC()		__syncthreads()
  #define EFA_XPU_WORK_GROUP_SIZE() \
	(blockDim.x * blockDim.y * blockDim.z)
  #define EFA_XPU_SHARED			__shared__
#else
  /*
   * Host builds, where every group is the calling thread alone. No kernel
   * runs these, but the gtests drive the header through them.
   */
  static inline int efa_xpu_host_popc(unsigned long long mask)
  {
	int n = 0;

	for (; mask; mask &= mask - 1)
		n++;
	return n;
  }
  #define EFA_XPU_FENCE_SYSTEM()		((void) 0)
  #define EFA_XPU_FENCE_DEVICE()		((void) 0)
  #define EFA_XPU_FENCE_BLOCK()		((void) 0)
  #define EFA_XPU_ATOMIC_CAS(ptr, exp, des) \
	(*(unsigned int *)(ptr) == (exp) ? \
		(*(unsigned int *)(ptr) = (des), (exp)) : \
		*(unsigned int *)(ptr))
  #define EFA_XPU_ATOMIC_EXCH(ptr, val) \
	({ unsigned int _o = *(unsigned int *)(ptr); \
	   *(unsigned int *)(ptr) = (val); _o; })
  #define EFA_XPU_ATOMIC_CAS_BLOCK(ptr, exp, des) \
	EFA_XPU_ATOMIC_CAS(ptr, exp, des)
  #define EFA_XPU_ATOMIC_EXCH_BLOCK(ptr, val) \
	EFA_XPU_ATOMIC_EXCH(ptr, val)
  #define EFA_XPU_ATOMIC_ADD(ptr, val) \
	({ unsigned int _o = *(unsigned int *)(ptr); \
	   *(unsigned int *)(ptr) = _o + (val); _o; })
  #define EFA_XPU_ATOMIC_ADD64(ptr, val) \
	({ unsigned long long _o = *(unsigned long long *)(ptr); \
	   *(unsigned long long *)(ptr) = _o + (val); _o; })
  #define EFA_XPU_ATOMIC_MIN(ptr, val) \
	({ unsigned int _o = *(unsigned int *)(ptr); \
	   if ((val) < _o) *(unsigned int *)(ptr) = (val); _o; })
  #define EFA_XPU_LOAD(ptr)	(*(volatile unsigned int *)(ptr))
  #define EFA_XPU_STORE(ptr, val)	(*(volatile unsigned int *)(ptr) = (val))
  #define EFA_XPU_LOAD64(ptr)	(*(volatile unsigned long long *)(ptr))
  #define EFA_XPU_THREAD_RANK()			0
  #define EFA_XPU_SUBGROUP_MASK()		1u
  #define EFA_XPU_SUBGROUP_LEADER_LANE(mask)	((void)(mask), 0)
  #define EFA_XPU_SUBGROUP_LANE()		0
  #define EFA_XPU_SUBGROUP_POPC(mask) \
	efa_xpu_host_popc((unsigned long long)(mask))
  #define EFA_XPU_SUBGROUP_SYNC(mask)		((void)(mask))
  #define EFA_XPU_SUBGROUP_BCAST(mask, val, lane) \
	((void)(mask), (void)(lane), (val))
  #define EFA_XPU_SUBGROUP_BALLOT(mask, pred)	((void)(mask), (pred) ? 1u : 0u)
  #define EFA_XPU_WORK_GROUP_SYNC()		((void) 0)
  #define EFA_XPU_WORK_GROUP_SIZE()		1
  #define EFA_XPU_SHARED
#endif
#endif /* FI_XPU_HAVE_EFA */

/*
 * Opaque device handle layouts — exported by the host-side functions
 */
/*
 * One NIC work queue. The cursors are 32-bit slot numbers that only move
 * forwards and wrap with the queue. ctx and slot_done are NULL where the
 * request ID carries the context.
 */
struct efa_xpu_wq {
	uint32_t  pc;		/* slots claimed by posters */
	uint32_t  released;	/* slots handed off to the next poster */
	uint32_t  db_rung;	/* last value written to the doorbell */
	uint32_t  db_lock;	/* orders the doorbell writes */
	int32_t   init_phase;	/* phase bit of the first pass */
	uint32_t  queue_mask;	/* entries - 1 */
	uint32_t  queue_size_shift; /* log2(entries) */
	uint32_t  max_batch;	/* descriptors staged between doorbells */
	uint32_t  entry_size;	/* descriptor size in bytes */
	uint8_t  *buf;		/* ring, mapped for the device */
	uint32_t *db;		/* doorbell, mapped for the device */
	const uint32_t *done;	/* completions consumed */
	uint32_t  depth;	/* descriptors the queue may hold at once */
	uint32_t  done_seen;	/* last value read through done */
	uint64_t *ctx;		/* context per slot, or NULL */
	const uint32_t *slot_done; /* completions consumed per slot, with ctx */
	uint32_t  shifted_gen;	/* QP generation, above the slot bits of req_id */
	uint32_t  pad0;
};

struct efa_xpu_ep {
	uint32_t		version;	/* FI_VERSION() of the exporter */
	uint32_t		pad0;
	struct efa_xpu_wq	sq;
	struct efa_xpu_wq	rq;
};

/*
 * A peer, as fi_av_lookup2() with FI_XPU returns it: the address handle
 * number and the remote QP number and QKEY an EFA send queue descriptor
 * addresses a peer with.
 */
struct efa_xpu_peer {
	uint16_t ahn;
	uint16_t remote_qpn;
	uint32_t remote_qkey;
};

/*
 * A memory registration, as fi_mr_get_xpu_desc() with FI_XPU returns it: the
 * local key an EFA descriptor names the registered buffer with. The reserved
 * word is always zero; it keeps the descriptor 8 bytes, so it can carry more
 * without mr_desc_size changing.
 */
struct efa_xpu_desc {
	uint32_t lkey;
	uint32_t reserved;
};

#ifdef FI_XPU_HAVE_EFA

/*
 * Handle resolution. Each efa_xpu_*() function receives the device copy of
 * the struct fid_xpu_ep, fid_xpu_cq or fid_xpu_cntr the host export call
 * filled in; its fid_xpu.prov_ctx is the device address of the full EFA
 * state. Resolve it before touching EFA-specific fields.
 */
FI_XPU_FUNC struct efa_xpu_ep *
efa_xpu_ep_resolve(void *ep)
{
	struct fid_xpu *fid = (struct fid_xpu *)ep;

	return (struct efa_xpu_ep *)(uintptr_t)fid->prov_ctx;
}

/*
 * Host/device version compatibility.
 *
 * A kernel built against this header may run on handles exported by an older
 * libfabric, so every handle carries the exporter's FI_VERSION() and the
 * kernel refuses one older than EFA_XPU_VERSION_MIN, the first release with
 * these layouts. It must not exceed this library's FI_VERSION(); bump it only
 * for an incompatible change. Read a field added later only when
 * FI_VERSION_GE(e->version, <its release>). A field optional within one
 * release needs its own validity flag instead.
 */
#define EFA_XPU_VERSION_MIN	FI_VERSION(2, 7)

FI_XPU_FUNC int
efa_xpu_ep_compat(struct efa_xpu_ep *ep)
{
	return FI_VERSION_GE(ep->version, EFA_XPU_VERSION_MIN);
}

/*
 * Cooperative scopes (see fi_xpu(3))
 *
 * A group-scope call is one operation for the group: every thread passes the
 * same arguments, the group meets at a barrier, the leader performs it, and
 * all leave with the leader's result. The entry barrier, plus the fence the
 * leader publishes its descriptor with, makes the group's earlier writes
 * visible, so a group can fill a buffer together and send it with one call.
 *
 * FI_XPU_WORK_ITEM calls are separate operations, but converged lanes of a
 * subgroup naming the same endpoint are coalesced into a batch that claims
 * slots together and rings one doorbell; each thread writes its own
 * descriptor. A thread arriving alone posts alone.
 *
 * Group-scope calls are collectives: a member that never reaches the call
 * leaves the others waiting. At FI_XPU_WORK_GROUP that is every thread of the
 * block (rank 0 leads); at FI_XPU_SUBGROUP every lane of the warp, converged
 * or not - a split warp still meets at the barrier and makes one operation.
 */
/*
 * How the threads of a group meet and pass values: not the scope a call was
 * made at, but what that scope, or a batch of work item posts, comes down to.
 */
enum efa_xpu_group_kind {
	EFA_XPU_GROUP_SELF,	/* one thread: meeting and passing are no-ops */
	EFA_XPU_GROUP_LANES,	/* the lanes of one warp in mask */
	EFA_XPU_GROUP_BLOCK,	/* every thread of the work group */
};

struct efa_xpu_group {
	enum efa_xpu_group_kind kind;
	int		   rank;	/* this thread's index in the group */
	int		   size;	/* threads taking part */
	int		   leader;	/* rank 0: does the group's bookkeeping */
	unsigned long long mask;	/* subgroup lanes taking part */
	int		   leader_lane;	/* the leader's lane in the subgroup */
	uint32_t	   bcast;	/* last value broadcast from the leader */
};

FI_XPU_FUNC void
efa_xpu_group_sync(struct efa_xpu_group *g)
{
	if (g->kind == EFA_XPU_GROUP_LANES)
		EFA_XPU_SUBGROUP_SYNC(g->mask);
	else if (g->kind == EFA_XPU_GROUP_BLOCK)
		EFA_XPU_WORK_GROUP_SYNC();
}

/*
 * Make the lanes in @mask, all of one warp, the group: the whole warp of a
 * subgroup call, or the lanes of a batch of work item posts.
 */
FI_XPU_FUNC void
efa_xpu_group_lanes(struct efa_xpu_group *g, unsigned long long mask)
{
	unsigned int lane = EFA_XPU_SUBGROUP_LANE();

	g->kind = EFA_XPU_GROUP_LANES;
	g->mask = mask;
	g->leader_lane = EFA_XPU_SUBGROUP_LEADER_LANE(mask);
	g->leader = (lane == (unsigned int) g->leader_lane);
	/*
	 * Rank is the count of mask lanes below this one, not the lane
	 * number, so ranks are dense and the reserved slot range contiguous.
	 */
	g->size = EFA_XPU_SUBGROUP_POPC(mask);
	g->rank = EFA_XPU_SUBGROUP_POPC(mask & ((1ULL << lane) - 1ULL));
	g->bcast = 0;
}

/**
 * Every lane of this thread's warp (fewer in a work group's partial last
 * warp): the subgroup an FI_XPU_SUBGROUP call is made by, converged or not
 * (fi_xpu(3)).
 */
FI_XPU_FUNC unsigned long long
efa_xpu_subgroup_warp_mask(void)
{
#ifdef EFA_XPU_DEVICE_COMPILE
	unsigned int width = (unsigned int) warpSize;
	unsigned int first = (unsigned int) EFA_XPU_THREAD_RANK() & ~(width - 1u);
	unsigned int lanes = (unsigned int) EFA_XPU_WORK_GROUP_SIZE() - first;

	if (lanes > width)
		lanes = width;
	return lanes >= 64u ? ~0ULL : (1ULL << lanes) - 1ULL;
#else
	return 1ULL;
#endif
}

FI_XPU_FUNC int
efa_xpu_group_enter(struct efa_xpu_group *g, int scope)
{
	g->kind = EFA_XPU_GROUP_SELF;
	g->mask = 0;
	g->leader_lane = 0;
	g->rank = 0;
	g->size = 1;
	g->bcast = 0;

	switch (scope) {
	case FI_XPU_WORK_ITEM:
		g->leader = 1;
		break;
	case FI_XPU_SUBGROUP:
		efa_xpu_group_lanes(g, efa_xpu_subgroup_warp_mask());
		break;
	case FI_XPU_WORK_GROUP:
		g->kind = EFA_XPU_GROUP_BLOCK;
		g->rank = (int) EFA_XPU_THREAD_RANK();
		g->size = (int) EFA_XPU_WORK_GROUP_SIZE();
		g->leader = (g->rank == 0);
		break;
	default:
		/* A scope this build does not know. */
		g->leader = 0;
		g->size = 0;
		return -FI_EOPNOTSUPP;
	}

	/* Entry barrier: the operation sees what every member prepared. */
	efa_xpu_group_sync(g);
	return 0;
}

/**
 * Whether @pred holds in every thread of the group. A batch takes a decision
 * for all its posts (deferring the doorbell) only if every thread asked.
 */
FI_XPU_FUNC int
efa_xpu_group_all(struct efa_xpu_group *g, int pred)
{
	if (g->kind != EFA_XPU_GROUP_LANES)
		return pred;

	return (EFA_XPU_SUBGROUP_BALLOT(g->mask, pred) & g->mask) == g->mask;
}

/**
 * Broadcast the leader's value to the group, e.g. the base of the slot range
 * only the leader claims. A group of one (work item scope, host build) already
 * has it.
 */
FI_XPU_FUNC uint32_t
efa_xpu_group_bcast_u32(struct efa_xpu_group *g, uint32_t val)
{
#if !defined(EFA_XPU_DEVICE_COMPILE) && defined(EFA_XPU_TEST_BCAST)
	/* A host build's unit tests emulate a group's broadcasts themselves. */
	return EFA_XPU_TEST_BCAST(g, val);
#endif
	if (g->leader)
		g->bcast = val;

	if (g->kind == EFA_XPU_GROUP_LANES) {
		g->bcast = (uint32_t) EFA_XPU_SUBGROUP_BCAST(g->mask, val,
							     g->leader_lane);
	}
#ifdef EFA_XPU_DEVICE_COMPILE
	else if (g->kind == EFA_XPU_GROUP_BLOCK) {
		EFA_XPU_SHARED uint32_t group_val;

		if (g->leader)
			group_val = val;
		EFA_XPU_WORK_GROUP_SYNC();
		g->bcast = group_val;
		/* Hold the group until every thread has read it, so the next
		 * call through here can reuse the same storage. */
		EFA_XPU_WORK_GROUP_SYNC();
	}
#endif
	return g->bcast;
}

/**
 * The lowest rank at which @pred holds, or the group size if none; the same
 * in every thread. Used by group CQ reads to stop at the first entry that is
 * not a successful completion.
 */
FI_XPU_FUNC uint32_t
efa_xpu_group_first(struct efa_xpu_group *g, int pred)
{
	if (g->kind == EFA_XPU_GROUP_LANES) {
		unsigned long long hits = (unsigned long long)
			EFA_XPU_SUBGROUP_BALLOT(g->mask, pred) & g->mask;
		int lane;

		if (!hits)
			return (uint32_t) g->size;
		lane = EFA_XPU_SUBGROUP_LEADER_LANE(hits);
		return (uint32_t) EFA_XPU_SUBGROUP_POPC(g->mask &
							((1ULL << lane) - 1ULL));
	}
#ifdef EFA_XPU_DEVICE_COMPILE
	if (g->kind == EFA_XPU_GROUP_BLOCK) {
		EFA_XPU_SHARED uint32_t group_first;
		uint32_t first;

		if (g->leader)
			group_first = (uint32_t) g->size;
		EFA_XPU_WORK_GROUP_SYNC();
		if (pred)
			EFA_XPU_ATOMIC_MIN(&group_first, (uint32_t) g->rank);
		EFA_XPU_WORK_GROUP_SYNC();
		first = group_first;
		/* Hold the group until every thread has read it, so the next
		 * call through here can reuse the same storage. */
		EFA_XPU_WORK_GROUP_SYNC();
		return first;
	}
#endif
	return pred ? 0 : (uint32_t) g->size;
}

/**
 * The lanes of @mask whose @val equals this lane's. CUDA uses
 * __match_any_sync() (sm_70+); elsewhere each round the lowest remaining lane
 * broadcasts its value and the matching lanes ballot and drop out, one round
 * per distinct value.
 */
FI_XPU_FUNC unsigned long long
efa_xpu_subgroup_match(unsigned long long mask, uint64_t val)
{
#if defined(__CUDACC__)
	return (unsigned long long) __match_any_sync((unsigned int) mask,
						     (unsigned long long) val);
#else
	unsigned long long left = mask, mine = 0;

	while (left) {
		int lead = EFA_XPU_SUBGROUP_LEADER_LANE(left);
		uint32_t lo = (uint32_t) EFA_XPU_SUBGROUP_BCAST(left, (uint32_t) val,
								lead);
		uint32_t hi = (uint32_t) EFA_XPU_SUBGROUP_BCAST(left,
					(uint32_t) (val >> 32), lead);
		uint64_t v = ((uint64_t) hi << 32) | lo;
		unsigned long long same = (unsigned long long)
			EFA_XPU_SUBGROUP_BALLOT(left, val == v) & left;

		if (val == v)
			mine = same;
		left &= ~same;
	}
	return mine;
#endif
}

/**
 * Make the converged subgroup lanes about to make a work item call on the
 * same @key (endpoint or queue) one batch with its own leader. Lanes naming
 * different objects, such as a proxy warp driving one QP per lane, form
 * separate batches. No thread waits for others; a lone thread is a batch of
 * one.
 */
FI_XPU_FUNC void
efa_xpu_group_coalesce(struct efa_xpu_group *g, const void *key)
{
	unsigned long long mask = (unsigned long long) EFA_XPU_SUBGROUP_MASK();
	uint64_t val = (uint64_t) (uintptr_t) key;

	efa_xpu_group_lanes(g, efa_xpu_subgroup_match(mask, val));
}

/**
 * Leave a group-scope call: every thread returns the leader's @ret. The
 * closing barrier also holds the group until the operation is issued.
 */
FI_XPU_FUNC int
efa_xpu_group_leave(struct efa_xpu_group *g, int ret)
{
	if (g->kind == EFA_XPU_GROUP_LANES)
		return EFA_XPU_SUBGROUP_BCAST(g->mask, ret, g->leader_lane);

#ifdef EFA_XPU_DEVICE_COMPILE
	if (g->kind == EFA_XPU_GROUP_BLOCK) {
		EFA_XPU_SHARED int group_ret;

		if (g->leader)
			group_ret = ret;
		EFA_XPU_WORK_GROUP_SYNC();
		ret = group_ret;
		/*
		 * Hold the group until every thread has read the result, so the
		 * next call through here can reuse the same storage.
		 */
		EFA_XPU_WORK_GROUP_SYNC();
	}
#endif
	return ret;
}

/*
 * Work queue production
 *
 * Posting is lock free. A poster claims a run of slots, one per descriptor,
 * with a compare and swap of pc, writes its descriptors, then rings the
 * doorbell once released reaches its first slot. Claiming keeps posters out
 * of each other's slots; ringing in slot order keeps the doorbell from naming
 * a descriptor still being written.
 */
/* The NIC stages at most max_batch descriptors between doorbells. */
FI_XPU_FUNC uint32_t
efa_xpu_wq_batch(struct efa_xpu_wq *wq)
{
	return wq->max_batch ? wq->max_batch : 1u;
}

/*
 * What the sharing mode lets a call do about the synchronization that orders
 * posters and flushers on a queue. FI_XPU_SHARE_SINGLE promises no other work
 * item is on the object, so it needs none. FI_XPU_SHARE_GROUP promises only
 * the work items of one group are, so its atomics only have to be visible
 * within the group (block scope). Any other mode, and a value this build does
 * not know since the mode cannot be verified, keeps device scope.
 */

/* The doorbell lock: orders the doorbell writes of posters and flushers. */
FI_XPU_FUNC void
efa_xpu_wq_db_lock(struct efa_xpu_wq *wq, int sharing_mode)
{
	switch (sharing_mode) {
	case FI_XPU_SHARE_SINGLE:
		break;
	case FI_XPU_SHARE_GROUP:
		while (EFA_XPU_ATOMIC_CAS_BLOCK(&wq->db_lock, 0u, 1u) != 0u)
			;
		break;
	case FI_XPU_SHARE_SAFE:
	default:
		while (EFA_XPU_ATOMIC_CAS(&wq->db_lock, 0u, 1u) != 0u)
			;
		break;
	}
}

FI_XPU_FUNC void
efa_xpu_wq_db_unlock(struct efa_xpu_wq *wq, int sharing_mode)
{
	switch (sharing_mode) {
	case FI_XPU_SHARE_SINGLE:
		break;
	case FI_XPU_SHARE_GROUP:
		EFA_XPU_ATOMIC_EXCH_BLOCK(&wq->db_lock, 0u);
		break;
	case FI_XPU_SHARE_SAFE:
	default:
		EFA_XPU_ATOMIC_EXCH(&wq->db_lock, 0u);
		break;
	}
}

/*
 * Claim the @n slots from @base by moving pc past them. Returns 0, or -1 if
 * another poster moved pc first and the caller must look again, which a
 * FI_XPU_SHARE_SINGLE caller never sees.
 */
FI_XPU_FUNC int
efa_xpu_wq_claim_slots(struct efa_xpu_wq *wq, uint32_t base, uint32_t n,
		       int sharing_mode)
{
	uint32_t seen;

	switch (sharing_mode) {
	case FI_XPU_SHARE_SINGLE:
		EFA_XPU_STORE(&wq->pc, base + n);
		return 0;
	case FI_XPU_SHARE_GROUP:
		seen = EFA_XPU_ATOMIC_CAS_BLOCK(&wq->pc, base, base + n);
		break;
	case FI_XPU_SHARE_SAFE:
	default:
		seen = EFA_XPU_ATOMIC_CAS(&wq->pc, base, base + n);
		break;
	}

	return seen == base ? 0 : -1;
}

/* Take the turn in slot order, which is what keeps the doorbell sane. */
FI_XPU_FUNC void
efa_xpu_wq_wait_turn(struct efa_xpu_wq *wq, uint32_t base, int sharing_mode)
{
	if (sharing_mode == FI_XPU_SHARE_SINGLE)
		return;

	while (EFA_XPU_LOAD(&wq->released) != base)
		;
}

/**
 * Ring the doorbell up to, not including, slot @target. The descriptors in
 * [db_rung, target) must already be published: a poster calling this holds the
 * turn, so earlier turn holders published theirs, and a flush rings only as far
 * as the turn has been handed on. @fenced means the caller issued a system
 * fence since observing the turn, which stands in for the first fence below.
 *
 * A flush rings without a turn and the doorbell must never go backwards, so
 * the write and the update of db_rung are done under db_lock, and @target is
 * tested again inside it: whoever held the lock before may have rung past it.
 */
FI_XPU_FUNC void
efa_xpu_wq_ring(struct efa_xpu_wq *wq, uint32_t target, int fenced,
		int sharing_mode)
{
	uint32_t db_rung;

	/*
	 * Acquire half of the handoff: the descriptors were published by
	 * other threads, so this only keeps the doorbell write from moving
	 * ahead of the read that observed the turn.
	 */
	if (!fenced)
		EFA_XPU_FENCE_SYSTEM();

	efa_xpu_wq_db_lock(wq, sharing_mode);

	db_rung = EFA_XPU_LOAD(&wq->db_rung);
	if ((int32_t)(target - db_rung) > 0) {
		*wq->db = target;
		EFA_XPU_FENCE_SYSTEM();	/* order the doorbell MMIO write */

		EFA_XPU_STORE(&wq->db_rung, target);
	}

	efa_xpu_wq_db_unlock(wq, sharing_mode);
}

/**
 * Ring the doorbell for everything written but left unrung. It rings to
 * released, not to pc: a slot in [released, pc) is claimed and still being
 * written. Nothing is waited for, so a flush cannot be what a poster is
 * blocked behind.
 */
FI_XPU_FUNC int
efa_xpu_wq_flush(struct efa_xpu_wq *wq, int sharing_mode)
{
	uint32_t target = EFA_XPU_LOAD(&wq->released);

	if (EFA_XPU_LOAD(&wq->db_rung) != target)
		efa_xpu_wq_ring(wq, target, 0, sharing_mode);

	return 0;
}

/**
 * How many of the @want slots from @base fit within the queue depth, judged
 * against done, the CQ reader's cursor. The cached done_seen is tried first,
 * so done, possibly host memory, is read only when the cache shows too little
 * room. Only CQ reads (often fi_cq_read() on the host) free room, so posts
 * return -FI_EAGAIN rather than wait, which could deadlock a kernel that also
 * reads its own completions.
 *
 * @fresh is set if done was read, so the caller must order that read before
 * its stores (see efa_xpu_wq_claim()).
 */
FI_XPU_FUNC uint32_t
efa_xpu_wq_room(struct efa_xpu_wq *wq, uint32_t base, uint32_t want,
		int *fresh)
{
	uint32_t seen, used;

	seen = EFA_XPU_LOAD(&wq->done_seen);
	used = base - seen;
	if (used > wq->depth || wq->depth - used < want) {
		*fresh = 1;
		seen = EFA_XPU_LOAD(wq->done);
		/*
		 * A hint for the next poster, so a racing store of an older
		 * value only costs it one more read of done.
		 */
		EFA_XPU_STORE(&wq->done_seen, seen);
		used = base - seen;
		if (used > wq->depth)
			return 0;
	}

	return wq->depth - used < want ? wq->depth - used : want;
}

/**
 * Whether @slot's context table entry is free: every earlier use of it has
 * had its completion read. slot >> queue_size_shift counts earlier uses of
 * entry slot & queue_mask and slot_done[entry] counts completions read there;
 * they are compared modulo the 32 - queue_size_shift pass bits by shifting
 * the difference left. The count only grows, so a free slot stays free for
 * its claimer.
 */
FI_XPU_FUNC int
efa_xpu_wq_slot_free(const struct efa_xpu_wq *wq, uint32_t slot)
{
	const uint32_t *done = &wq->slot_done[slot & wq->queue_mask];
	uint32_t pass = slot >> wq->queue_size_shift;

	return !(uint32_t)((EFA_XPU_LOAD(done) - pass) << wq->queue_size_shift);
}

/**
 * Claim slots for batch @g; returns the count and the first slot in @base,
 * the same in every thread. The batch gets a prefix of its ranks: those within
 * the depth (efa_xpu_wq_room()) and, with a context table, those with free
 * entries up to the first busy one (efa_xpu_wq_slot_free()). The rest get
 * -FI_EAGAIN. The leader claims with a compare and swap of pc and retries if
 * another poster claimed in between.
 */
FI_XPU_FUNC uint32_t
efa_xpu_wq_claim(struct efa_xpu_wq *wq, struct efa_xpu_group *g,
		 uint32_t *base, int sharing_mode)
{
	uint32_t want = (uint32_t) g->size;
	uint32_t b = 0, n;
	int fresh = 0;

	for (;;) {
		if (g->leader)
			b = EFA_XPU_LOAD(&wq->pc);
		b = efa_xpu_group_bcast_u32(g, b);

		n = want;
		if (wq->ctx)
			n = efa_xpu_group_first(g, !efa_xpu_wq_slot_free(
				wq, b + (uint32_t) g->rank));

		if (g->leader) {
			n = efa_xpu_wq_room(wq, b, n, &fresh);
			/* ~0u: another poster claimed first, look again. */
			if (n && efa_xpu_wq_claim_slots(wq, b, n, sharing_mode))
				n = ~0u;
		}
		n = efa_xpu_group_bcast_u32(g, n);
		if (n != ~0u)
			break;
	}

	/*
	 * Order the reads that found the slots and entries free before the
	 * stores that fill them. A claim the cache had room for read nothing
	 * new: the poster that last read done fenced after it.
	 */
	if (n && (fresh || wq->ctx))
		EFA_XPU_FENCE_DEVICE();
	*base = b;
	return n;
}

/**
 * Wait until the @count claimed slots from @base may be written without the
 * unrung run exceeding the NIC staging limit. This waits only for
 * earlier posters still in their post calls, never for completions; depth was
 * checked at claim time (efa_xpu_wq_claim()).
 */
FI_XPU_FUNC void
efa_xpu_wq_wait_room(struct efa_xpu_wq *wq, uint32_t base, uint32_t count,
		     int sharing_mode)
{
	uint32_t max_batch = efa_xpu_wq_batch(wq);
	uint32_t next = base + count;

	/*
	 * Ring rather than wait to be rung: a poster that deferred its
	 * doorbell has already handed on the turn and will not return. Only
	 * the turn holder rings, up to its own first slot, below which every
	 * deferred descriptor is already written.
	 */
	while ((next - EFA_XPU_LOAD(&wq->db_rung)) > max_batch) {
		if (EFA_XPU_LOAD(&wq->released) == base) {
			uint32_t db_rung = EFA_XPU_LOAD(&wq->db_rung);

			if (db_rung != base)
				efa_xpu_wq_ring(wq, base, 0, sharing_mode);
		}
	}
}

/**
 * Pass the turn for the @count slots from @base to the next poster, ringing
 * the doorbell first unless @defer leaves it to a later post. The descriptors
 * must already be published, since a fence orders only its own thread's
 * writes. The exception is @solo, a batch of one: its descriptor is the
 * caller's, so it is published here after taking the turn, and that one fence
 * also orders the doorbell after the observed handoff.
 */
FI_XPU_FUNC void
efa_xpu_wq_handoff(struct efa_xpu_wq *wq, uint32_t base, uint32_t count,
		   int defer, int solo, int sharing_mode)
{
	uint32_t next = base + count;
	uint32_t db_rung;

	efa_xpu_wq_wait_turn(wq, base, sharing_mode);

	if (solo)
		EFA_XPU_FENCE_SYSTEM();

	db_rung = EFA_XPU_LOAD(&wq->db_rung);

	/*
	 * Ring past this run, not just the deferred ones: holding the turn
	 * means everything below is written, so one doorbell drains it all.
	 */
	if (!defer || (next - db_rung) >= efa_xpu_wq_batch(wq))
		efa_xpu_wq_ring(wq, next, solo, sharing_mode);

	EFA_XPU_STORE(&wq->released, next);
}

/*
 * Batch posting
 *
 * A batch is the work item posts that reach a queue together (see
 * efa_xpu_group_coalesce()). The leader claims one contiguous run of slots
 * (efa_xpu_wq_claim()) and broadcasts its base, each thread writes its own
 * descriptor at base + rank, and the leader hands the descriptors to the NIC.
 *
 * The run is walked in chunks of at most max_batch, the number of
 * descriptors the NIC stages between doorbells:
 *
 *	efa_xpu_post_begin(&p, wq, &g, flags);
 *	while (efa_xpu_post_next(&p))
 *		if (p.active)
 *			<write this thread's descriptor into slot p.slot>
 *
 * efa_xpu_post_next() closes the previous chunk before opening the next, so
 * the loop body needs no barrier. Closing a chunk is a barrier across the
 * batch, so every thread must run the loop to completion, active or not.
 */
struct efa_xpu_post {
	struct efa_xpu_wq	*wq;
	struct efa_xpu_group	*g;
	uint32_t		base;		/* the batch's first slot */
	uint32_t		size;		/* ranks granted a slot */
	uint32_t		next_rank;	/* rank the next chunk starts at */
	uint32_t		chunk_base;	/* the open chunk's first slot */
	uint32_t		chunk_size;
	uint32_t		slot;		/* this thread's slot, if active */
	int			active;		/* this thread writes this chunk */
	int			open;		/* a chunk is open */
	int			defer;		/* FI_MORE: leave the doorbell */
	int			sharing_mode;
};

FI_XPU_FUNC void
efa_xpu_post_begin(struct efa_xpu_post *p, struct efa_xpu_wq *wq,
		   struct efa_xpu_group *g, uint64_t flags,
		   int sharing_mode)
{
	uint32_t base = 0;

	p->wq = wq;
	p->g = g;
	p->next_rank = 0;
	p->chunk_base = 0;
	p->chunk_size = 0;
	p->slot = 0;
	p->active = 0;
	p->open = 0;
	p->defer = efa_xpu_group_all(g, !!(flags & FI_MORE));
	p->sharing_mode = sharing_mode;

	/* One claim for the batch, which is what makes the run contiguous. */
	p->size = efa_xpu_wq_claim(wq, g, &base, p->sharing_mode);
	p->base = base;
}

/* What a member of the batch returns: 0 if it was granted a slot. */
FI_XPU_FUNC int
efa_xpu_post_result(const struct efa_xpu_post *p)
{
	return (uint32_t) p->g->rank < p->size ? 0 : -FI_EAGAIN;
}

FI_XPU_FUNC void
efa_xpu_post_open(struct efa_xpu_post *p)
{
	struct efa_xpu_group *g = p->g;
	uint32_t max_batch = efa_xpu_wq_batch(p->wq);
	uint32_t first = p->next_rank;
	uint32_t size = p->size - first;

	if (size > max_batch)
		size = max_batch;

	p->chunk_base = p->base + first;
	p->chunk_size = size;
	p->next_rank = first + size;

	/*
	 * The leader makes room for the whole chunk before any of it is written,
	 * so the batch waits once here instead of once per thread.
	 */
	if (g->leader)
		efa_xpu_wq_wait_room(p->wq, p->chunk_base, size, p->sharing_mode);
	efa_xpu_group_sync(g);

	p->active = ((uint32_t)g->rank >= first &&
		     (uint32_t)g->rank < p->next_rank);
	p->slot = p->active ? p->chunk_base + ((uint32_t)g->rank - first) : 0;
	p->open = 1;
}

FI_XPU_FUNC void
efa_xpu_post_close(struct efa_xpu_post *p)
{
	struct efa_xpu_group *g = p->g;

	/*
	 * A batch of one (every group-scope post, or a lone work item post) has
	 * no other descriptor to wait for: its fence is taken after the turn
	 * (efa_xpu_wq_handoff()), so one fence publishes the descriptor and
	 * orders the doorbell, with no group to hold.
	 */
	if (g->size == 1) {
		efa_xpu_wq_handoff(p->wq, p->chunk_base, p->chunk_size,
				   p->defer, 1, p->sharing_mode);
		p->open = 0;
		return;
	}

	/*
	 * A fence orders only the issuing thread's writes, so each thread
	 * publishes its own descriptor before the leader hands the chunk on.
	 */
	EFA_XPU_FENCE_SYSTEM();
	efa_xpu_group_sync(g);

	if (g->leader)
		efa_xpu_wq_handoff(p->wq, p->chunk_base, p->chunk_size,
				   p->defer, 0, p->sharing_mode);

	/*
	 * Hold the group until the chunk is handed on, so the next chunk sees a
	 * release cursor that covers this one. Not needed after the last chunk.
	 */
	if (p->next_rank < p->size)
		efa_xpu_group_sync(g);
	p->open = 0;
}

FI_XPU_FUNC int
efa_xpu_post_next(struct efa_xpu_post *p)
{
	if (p->open)
		efa_xpu_post_close(p);

	if (p->next_rank >= p->size)
		return 0;

	efa_xpu_post_open(p);
	return 1;
}

/*
 * Copy @size bytes (a multiple of 8) to the MMIO ring as 64-bit stores, like
 * the host's mmio_memcpy_x64(). @src is read with memcpy, not through a
 * uint64_t pointer, which the compiler may assume does not alias the
 * descriptor's field stores.
 */
FI_XPU_FUNC void
efa_xpu_mmio_memcpy_x64(uint64_t *dst, const void *src, size_t size)
{
	size_t i;

	for (i = 0; i < size / sizeof(*dst); i++) {
		uint64_t word;

		memcpy(&word, (const uint8_t *) src + i * sizeof(word),
		       sizeof(word));
		dst[i] = word;
	}
}

/*
 * Write the WQE's request ID: the application's context with 64-bit request
 * IDs, or the slot when the context goes in the queue's context table (see
 * efa_xpu_post_wqe_batch()).
 */
FI_XPU_FUNC void
efa_xpu_set_wrid(struct efa_io_tx_meta_desc *md, void *context)
{
	uint64_t wr_id = (uint64_t)(uintptr_t)context;

	md->req_id = (uint16_t)wr_id;
	md->req_id_ex.w[0] = (uint16_t)(wr_id >> 16);
	md->req_id_ex.w[1] = (uint16_t)(wr_id >> 32);
	md->req_id_ex.w[2] = (uint16_t)(wr_id >> 48);
}

/**
 * Post one send queue descriptor per thread of the batch @g.
 *
 * Each thread's WQE arrives built; this adds the slot-dependent parts: the
 * phase bit and the request ID. With 64-bit request IDs that is @context;
 * otherwise it is the slot, and @context is stored in the queue's context
 * table before the fence that publishes the descriptor.
 *
 * Returns 0 if posted, or -FI_EAGAIN if the queue had no room (see
 * efa_xpu_wq_claim()).
 */
FI_XPU_FUNC int
efa_xpu_post_wqe_batch(struct efa_xpu_ep *ep, struct efa_xpu_group *g,
		       struct efa_io_tx_wqe *wqe, size_t wqe_len,
		       void *context, uint64_t flags, int sharing_mode)
{
	struct efa_xpu_post p;

	efa_xpu_post_begin(&p, &ep->sq, g, flags, sharing_mode);

	while (efa_xpu_post_next(&p)) {
		uint32_t sq_offset;
		uint32_t entry_size;
		uint32_t copy_len;
		uint32_t tail;

		if (!p.active)
			continue;

		/* Phase bit */
		wqe->meta.ctrl2 &= (uint8_t)~EFA_IO_TX_META_DESC_PHASE_MASK;
		if ((ep->sq.init_phase ^
		     (int)(p.slot >> ep->sq.queue_size_shift)) & 1)
			wqe->meta.ctrl2 |= EFA_IO_TX_META_DESC_PHASE_MASK;

		if (ep->sq.ctx) {
			ep->sq.ctx[p.slot & ep->sq.queue_mask] =
				(uint64_t)(uintptr_t)context;
			efa_xpu_set_wrid(&wqe->meta, (void *)(uintptr_t)
					 ((p.slot & ep->sq.queue_mask) |
					  ep->sq.shifted_gen));
		} else {
			efa_xpu_set_wrid(&wqe->meta, context);
		}

		/*
		 * Write the descriptor to its slot of the SQ ring (BAR MMIO).
		 * The ring strides by the entry size the device reported, which
		 * is wider than a narrow descriptor on a queue created for wide
		 * entries, and the tail past the descriptor is zeroed so a slot
		 * reused on a later pass carries nothing of its last occupant.
		 */
		entry_size = ep->sq.entry_size;
		sq_offset = (p.slot & ep->sq.queue_mask) * entry_size;
		copy_len = wqe_len < entry_size ? (uint32_t)wqe_len : entry_size;
		efa_xpu_mmio_memcpy_x64((uint64_t *)(ep->sq.buf + sq_offset),
					wqe, copy_len);
		for (tail = copy_len; tail < entry_size;
		     tail += sizeof(uint64_t))
			*(uint64_t *)(ep->sq.buf + sq_offset + tail) = 0;
	}

	return efa_xpu_post_result(&p);
}

/*
 * Post this thread's send queue descriptor of @wqe_len bytes, in a batch with
 * the converged lanes posting with it.
 */
FI_XPU_FUNC int
efa_xpu_post_wqe(struct efa_xpu_ep *ep, struct efa_io_tx_wqe *wqe,
		 size_t wqe_len, void *context, uint64_t flags,
		 int sharing_mode)
{
	struct efa_xpu_group batch;

	efa_xpu_group_coalesce(&batch, ep);
	return efa_xpu_post_wqe_batch(ep, &batch, wqe, wqe_len, context, flags,
				      sharing_mode);
}

FI_XPU_FUNC void
efa_xpu_set_rx_desc(struct efa_io_rx_desc *rqe, uint64_t addr, size_t len,
		    uint32_t lkey, uint16_t req_id, int last)
{
	rqe->buf_addr_lo = (uint32_t)(addr & 0xFFFFFFFF);
	rqe->buf_addr_hi = (uint32_t)(addr >> 32);
	rqe->req_id = req_id;
	rqe->length = len > UINT16_MAX ? UINT16_MAX : (uint16_t)len;
	rqe->lkey_ctrl = (lkey & EFA_IO_RX_DESC_LKEY_MASK) |
			 EFA_IO_RX_DESC_FIRST_MASK |
			 (last ? EFA_IO_RX_DESC_LAST_MASK : 0);
}

/**
 * Post one receive descriptor per thread of the batch @g.
 *
 * Room is bounded as on the send queue (see efa_xpu_wq_claim()). A receive
 * descriptor has no phase bit and a 16-bit request ID, which carries the
 * slot; @context goes in the queue's context table at that slot.
 *
 * Returns 0 or -FI_EAGAIN per thread, as efa_xpu_post_wqe_batch() does.
 */
FI_XPU_FUNC int
efa_xpu_post_rqe_batch(struct efa_xpu_ep *ep, struct efa_xpu_group *g,
		       void *buf, size_t len, uint32_t lkey, void *context,
		       uint64_t flags, int sharing_mode)
{
	struct efa_xpu_post p;

	efa_xpu_post_begin(&p, &ep->rq, g, flags, sharing_mode);

	while (efa_xpu_post_next(&p)) {
		struct efa_io_rx_desc rqe;
		uint32_t entry_size;
		uint32_t rq_offset;
		uint32_t *dst;
		size_t i;

		if (!p.active)
			continue;

		if (ep->rq.ctx) {
			ep->rq.ctx[p.slot & ep->rq.queue_mask] =
				(uint64_t)(uintptr_t)context;
		}

		efa_xpu_set_rx_desc(&rqe, (uint64_t)(uintptr_t)buf, len, lkey,
				    (uint16_t)((p.slot & ep->rq.queue_mask) |
					       ep->rq.shifted_gen), 1);

		/*
		 * Strided by the reported entry size and zero-filled past the
		 * descriptor, and gathered with memcpy, for the reasons given
		 * in efa_xpu_post_wqe_batch() and efa_xpu_mmio_memcpy_x64().
		 */
		entry_size = ep->rq.entry_size;
		rq_offset = (p.slot & ep->rq.queue_mask) * entry_size;
		dst = (uint32_t *)(ep->rq.buf + rq_offset);
		for (i = 0; i < entry_size / sizeof(*dst); i++) {
			uint32_t word = 0;

			if (i < sizeof(rqe) / sizeof(word))
				memcpy(&word,
				       (const uint8_t *)&rqe + i * sizeof(word),
				       sizeof(word));
			dst[i] = word;
		}
	}

	return efa_xpu_post_result(&p);
}

/* Post this thread's receive descriptor, batched as on the send queue. */
FI_XPU_FUNC int
efa_xpu_post_rqe(struct efa_xpu_ep *ep, void *buf, size_t len, uint32_t lkey,
		 void *context, uint64_t flags, int sharing_mode)
{
	struct efa_xpu_group batch;

	efa_xpu_group_coalesce(&batch, ep);
	return efa_xpu_post_rqe_batch(ep, &batch, buf, len, lkey, context, flags,
				      sharing_mode);
}

FI_XPU_FUNC void
efa_xpu_init_meta(struct efa_io_tx_meta_desc *md, uint32_t op_type,
		  struct efa_xpu_peer *peer)
{
	md->ctrl1 = (uint8_t)(EFA_IO_TX_META_DESC_META_DESC_MASK |
			      (op_type & EFA_IO_TX_META_DESC_OP_TYPE_MASK));
	md->ctrl2 = (uint8_t)(EFA_IO_TX_META_DESC_FIRST_MASK |
			      EFA_IO_TX_META_DESC_LAST_MASK |
			      EFA_IO_TX_META_DESC_COMP_REQ_MASK);
	md->ah = peer->ahn;
	md->dest_qp_num = peer->remote_qpn;
	md->qkey = peer->remote_qkey;
}

FI_XPU_FUNC void
efa_xpu_init_wqe(struct efa_io_tx_wqe *wqe,
		    uint32_t op_type, struct efa_xpu_peer *peer)
{
	memset(wqe, 0, sizeof(*wqe));
	efa_xpu_init_meta(&wqe->meta, op_type, peer);
}


FI_XPU_FUNC void
efa_xpu_set_remote(struct efa_io_remote_mem_addr *d,
		      uint32_t key, uint64_t addr, uint32_t len)
{
	d->length = len;
	d->rkey = key;
	d->buf_addr_lo = (uint32_t)(addr & 0xFFFFFFFF);
	d->buf_addr_hi = (uint32_t)(addr >> 32);
}

FI_XPU_FUNC void
efa_xpu_set_buf(struct efa_io_tx_buf_desc *d,
		   uint32_t key, uint64_t addr, uint32_t len)
{
	d->length = len;
	d->lkey = key & EFA_IO_TX_BUF_DESC_LKEY_MASK;
	d->buf_addr_lo = (uint32_t)(addr & 0xFFFFFFFF);
	d->buf_addr_hi = (uint32_t)(addr >> 32);
}

/*
 * The immediate as the host writes it: byte swapped from the application's
 * value, like be32toh() on a little-endian host (efa_send_wr_set_imm_data()).
 * Written out so the header compiles under CUDA and HIP.
 */
FI_XPU_FUNC void
efa_xpu_set_imm(struct efa_io_tx_meta_desc *md, uint64_t data)
{
	uint32_t v = (uint32_t)data;

	md->immediate_data = (v << 24) | ((v & 0xFF00u) << 8) |
			     ((v >> 8) & 0xFF00u) | (v >> 24);
	md->ctrl1 |= EFA_IO_TX_META_DESC_HAS_IMM_MASK;
}

/*
 * Build the descriptor of a device data transfer call from its arguments, as
 * both a direct post and a prepared FI_WR work request do.
 */
FI_XPU_FUNC void
efa_xpu_wqe_write(struct efa_io_tx_wqe *wqe, struct efa_xpu_peer *peer,
		  const void *buf, size_t len, uint32_t lkey, uint64_t addr,
		  uint64_t key, uint64_t data, uint64_t flags)
{
	efa_xpu_init_wqe(wqe, EFA_IO_RDMA_WRITE, peer);
	if (flags & FI_REMOTE_CQ_DATA)
		efa_xpu_set_imm(&wqe->meta, data);
	efa_xpu_set_remote(&wqe->data.rdma_req.remote_mem,
			   (uint32_t)key, addr, (uint32_t)len);
	efa_xpu_set_buf(&wqe->data.rdma_req.local_mem[0], lkey,
			(uint64_t)(uintptr_t)buf, (uint32_t)len);
	wqe->meta.length = 1;
}

FI_XPU_FUNC void
efa_xpu_wqe_read(struct efa_io_tx_wqe *wqe, struct efa_xpu_peer *peer,
		 void *buf, size_t len, uint32_t lkey, uint64_t addr,
		 uint64_t key)
{
	efa_xpu_init_wqe(wqe, EFA_IO_RDMA_READ, peer);
	efa_xpu_set_remote(&wqe->data.rdma_req.remote_mem,
			   (uint32_t)key, addr, (uint32_t)len);
	efa_xpu_set_buf(&wqe->data.rdma_req.local_mem[0], lkey,
			(uint64_t)(uintptr_t)buf, (uint32_t)len);
	wqe->meta.length = 1;
}

FI_XPU_FUNC void
efa_xpu_wqe_send(struct efa_io_tx_wqe *wqe, struct efa_xpu_peer *peer,
		 const void *buf, size_t len, uint32_t lkey, uint64_t data,
		 uint64_t flags)
{
	efa_xpu_init_wqe(wqe, EFA_IO_SEND, peer);
	if (flags & FI_REMOTE_CQ_DATA)
		efa_xpu_set_imm(&wqe->meta, data);
	efa_xpu_set_buf(&wqe->data.sgl[0], lkey,
			(uint64_t)(uintptr_t)buf, (uint32_t)len);
	wqe->meta.length = 1;
}

/*
 * Device-side data transfer operations. The sharing mode decides how much a
 * post synchronizes with other threads (see efa_xpu_wq_db_lock()).
 */
FI_XPU_FUNC int
efa_xpu_write(void *ep, const void *buf, size_t len, void *desc,
		 uint64_t data, void *dest_addr, uint64_t addr,
		 uint64_t key, void *context, uint64_t flags, int scope,
		 int sharing_mode)
{
	struct efa_xpu_ep *e = efa_xpu_ep_resolve(ep);
	struct efa_xpu_desc *d = (struct efa_xpu_desc *)desc;
	struct efa_xpu_peer *p = (struct efa_xpu_peer *)dest_addr;
	struct efa_xpu_group g;
	struct efa_io_tx_wqe wqe;
	int ret;

	if (!efa_xpu_ep_compat(e))
		return -FI_EOPNOTSUPP;

	ret = efa_xpu_group_enter(&g, scope);
	if (ret)
		return ret;

	/*
	 * A group-scope call is one operation, so only the leader posts it; at
	 * work item scope every thread is its own leader.
	 */
	if (g.leader) {
		efa_xpu_wqe_write(&wqe, p, buf, len, d->lkey, addr, key, data,
				  flags);
		ret = efa_xpu_post_wqe(e, &wqe, sizeof(wqe), context, flags,
				       sharing_mode);
	}

	return efa_xpu_group_leave(&g, ret);
}

FI_XPU_FUNC int
efa_xpu_read(void *ep, void *buf, size_t len, void *desc,
		void *src_addr, uint64_t addr, uint64_t key,
		void *context, uint64_t flags, int scope, int sharing_mode)
{
	struct efa_xpu_ep *e = efa_xpu_ep_resolve(ep);
	struct efa_xpu_desc *d = (struct efa_xpu_desc *)desc;
	struct efa_xpu_peer *p = (struct efa_xpu_peer *)src_addr;
	struct efa_xpu_group g;
	struct efa_io_tx_wqe wqe;
	int ret;

	if (!efa_xpu_ep_compat(e))
		return -FI_EOPNOTSUPP;

	ret = efa_xpu_group_enter(&g, scope);
	if (ret)
		return ret;

	/* The group's one operation, as for efa_xpu_write(). */
	if (g.leader) {
		efa_xpu_wqe_read(&wqe, p, buf, len, d->lkey, addr, key);
		ret = efa_xpu_post_wqe(e, &wqe, sizeof(wqe), context, flags,
				       sharing_mode);
	}

	return efa_xpu_group_leave(&g, ret);
}

FI_XPU_FUNC int
efa_xpu_send(void *ep, const void *buf, size_t len, void *desc,
		uint64_t data, void *dest_addr, void *context,
		uint64_t flags, int scope, int sharing_mode)
{
	struct efa_xpu_ep *e = efa_xpu_ep_resolve(ep);
	struct efa_xpu_desc *d = (struct efa_xpu_desc *)desc;
	struct efa_xpu_peer *p = (struct efa_xpu_peer *)dest_addr;
	struct efa_xpu_group g;
	struct efa_io_tx_wqe wqe;
	int ret;

	if (!efa_xpu_ep_compat(e))
		return -FI_EOPNOTSUPP;

	ret = efa_xpu_group_enter(&g, scope);
	if (ret)
		return ret;

	/* The group's one operation, as for efa_xpu_write(). */
	if (g.leader) {
		efa_xpu_wqe_send(&wqe, p, buf, len, d->lkey, data, flags);
		ret = efa_xpu_post_wqe(e, &wqe, sizeof(wqe), context, flags,
				       sharing_mode);
	}

	return efa_xpu_group_leave(&g, ret);
}

FI_XPU_FUNC int
efa_xpu_recv(void *ep, void *buf, size_t len, void *desc,
		void *src_addr, void *context, uint64_t flags, int scope,
		int sharing_mode)
{
	struct efa_xpu_ep *e = efa_xpu_ep_resolve(ep);
	struct efa_xpu_desc *d = (struct efa_xpu_desc *)desc;
	struct efa_xpu_group g;
	int ret;

	(void)src_addr;

	if (!efa_xpu_ep_compat(e))
		return -FI_EOPNOTSUPP;

	ret = efa_xpu_group_enter(&g, scope);
	if (ret)
		return ret;

	/* The group's one receive, as on the send queue. */
	if (g.leader)
		ret = efa_xpu_post_rqe(e, buf, len, d->lkey, context, flags,
				       sharing_mode);

	return efa_xpu_group_leave(&g, ret);
}

#include "fi_xpu_device_efa_wr.h"

#endif /* FI_XPU_HAVE_EFA */

#endif /* FI_XPU_DEVICE_EFA_H */
