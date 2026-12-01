/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. */

#ifndef FI_XPU_DEVICE_EFA_H
#define FI_XPU_DEVICE_EFA_H

/*
 * EFA provider - XPU device-side layouts.
 *
 * The host export calls fill in the endpoint, CQ and counter handles below
 * and copy them to device memory. The structs are defined only so the device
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
#include <rdma/fi_xpu.h>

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
	uint32_t		sq_size;
	uint32_t		pad1;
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

#endif /* FI_XPU_HAVE_EFA */

#endif /* FI_XPU_DEVICE_EFA_H */
