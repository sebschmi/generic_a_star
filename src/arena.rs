//! Storage of the nodes of an A* search.
//!
//! The nodes live in a [`NodeArena`] and are referred to by [`NodeIndex`].
//! The open and closed lists only store these indices.
//!
//! The integer type of the indices is chosen with the type parameter `I` (see [`ArenaIndex`]).
//! It defaults to [`u32`], which keeps the open and closed lists small, but limits the arena to `u32::MAX` nodes.
//! Searches that need more nodes use [`u64`].

use std::{
    fmt::{Debug, Display},
    hash::Hash,
    ptr::NonNull,
};

use crate::reset::Reset;

mod sealed {
    pub trait Sealed {}

    impl Sealed for u16 {}
    impl Sealed for u32 {}
    impl Sealed for u64 {}
}

/// The integer type of a [`NodeIndex`].
///
/// It is implemented for [`u32`] (the default) and [`u64`], and for [`u16`], which is mainly useful to test how
/// a search handles a full arena.
/// An arena with index type `I` holds at most [`ArenaIndex::CAPACITY`] nodes at the same time.
///
/// This trait is sealed, so it cannot be implemented outside of this crate.
pub trait ArenaIndex:
    sealed::Sealed + Copy + Eq + Ord + Hash + Debug + Display + Send + Sync + 'static
{
    /// The name of the type, e.g. `"u32"`.
    const NAME: &'static str;

    /// The maximum number of nodes in an arena with this index type.
    ///
    /// This is the maximum value of the type (as `usize`, saturated if `usize` is smaller),
    /// such that the largest index is one less than the maximum value.
    const CAPACITY: usize;

    /// Converts a slot number below [`Self::CAPACITY`] into an index.
    fn from_usize(index: usize) -> Self;

    /// Converts the index into a slot number.
    fn as_usize(self) -> usize;
}

macro_rules! impl_arena_index {
    ($($type:ty),*) => {
        $(
            impl ArenaIndex for $type {
                const NAME: &'static str = stringify!($type);

                const CAPACITY: usize = if <$type>::MAX as u128 > usize::MAX as u128 {
                    usize::MAX
                } else {
                    <$type>::MAX as usize
                };

                #[inline]
                fn from_usize(index: usize) -> Self {
                    debug_assert!(index < Self::CAPACITY);
                    index as $type
                }

                #[inline]
                fn as_usize(self) -> usize {
                    self as usize
                }
            }
        )*
    };
}

impl_arena_index!(u16, u32, u64);

/// The index of a node in a [`NodeArena`].
///
/// Its integer type `I` is [`u32`] by default, see [`ArenaIndex`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NodeIndex<I: ArenaIndex = u32>(I);

impl<I: ArenaIndex> NodeIndex<I> {
    /// Returns the index as `usize`.
    #[inline]
    pub fn as_usize(self) -> usize {
        self.0.as_usize()
    }
}

impl<I: ArenaIndex> Display for NodeIndex<I> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// The error of inserting a node into a full [`NodeArena`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, thiserror::Error)]
#[error(
    "the A* node arena is full: it can hold at most {capacity} nodes with {index_type} node indices"
)]
pub struct ArenaFullError {
    /// The maximum number of nodes in the arena, see [`ArenaIndex::CAPACITY`].
    pub capacity: usize,
    /// The name of the index type of the arena, see [`ArenaIndex::NAME`].
    pub index_type: &'static str,
}

impl ArenaFullError {
    /// Creates the error for an arena with index type `I`.
    #[cold]
    #[inline(never)]
    pub fn new<I: ArenaIndex>() -> Self {
        Self {
            capacity: I::CAPACITY,
            index_type: I::NAME,
        }
    }
}

/// Panics because a node index is not below the slot count of the arena.
///
/// The panics of the slot lookups are not inlined, so they do not bloat the inlined lookups.
#[cold]
#[inline(never)]
fn index_out_of_bounds(index: usize, slot_count: usize) -> ! {
    panic!("node index {index} is out of bounds (the arena has {slot_count} slots)")
}

/// Panics because the node at the given index was removed or taken.
#[cold]
#[inline(never)]
fn removed_node(index: usize) -> ! {
    panic!("node {index} was removed from the arena")
}

/// The base-2 logarithm of the number of slots of a chunk.
///
/// Under Miri, chunks are small, so the tests cross chunk boundaries without inserting many nodes.
#[cfg(not(miri))]
const CHUNK_SIZE_LOG2: u32 = 16;
#[cfg(miri)]
const CHUNK_SIZE_LOG2: u32 = 4;
pub(crate) const CHUNK_SIZE: usize = 1 << CHUNK_SIZE_LOG2;

/// Stores the nodes of an A* search.
///
/// Nodes are stored in chunks of `2^16` slots, so growing a large arena never copies all nodes or needs twice the memory.
/// Each chunk is allocated with its full capacity, but the operating system only maps the pages that are used.
/// Chunks are never reallocated, so a node does not move while it is in the arena.
/// Slots of removed nodes are reused by later insertions.
///
/// [`Reset::reset`] removes all nodes, but keeps the chunks for reuse.
///
/// The arena holds at most [`I::CAPACITY`](ArenaIndex::CAPACITY) nodes at the same time.
/// Inserting more returns an [`ArenaFullError`].
pub struct NodeArena<Node, I: ArenaIndex = u32> {
    /// Each chunk has a capacity of exactly [`CHUNK_SIZE`] slots and is never reallocated.
    ///
    /// Invariant: slot `i` is at `chunks[i / CHUNK_SIZE][i % CHUNK_SIZE]`, and every slot below `slot_count`
    /// is initialised (as `Some` or `None`), i.e. it is below the length of its chunk.
    /// Chunks after the one that contains slot `slot_count - 1` are empty (they are kept for reuse after a reset).
    chunks: Vec<Vec<Option<Node>>>,
    /// The number of slots in use or free, i.e. the index of the next new slot.
    slot_count: usize,
    /// Slots whose node was removed.
    free_slots: Vec<NodeIndex<I>>,
}

impl<Node, I: ArenaIndex> NodeArena<Node, I> {
    /// Creates an empty arena without allocating.
    pub fn new() -> Self {
        Self {
            chunks: Vec::new(),
            slot_count: 0,
            free_slots: Vec::new(),
        }
    }

    /// Returns the number of nodes in the arena.
    pub fn len(&self) -> usize {
        self.slot_count - self.free_slots.len()
    }

    /// Returns true if the arena contains no nodes.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the number of slots in use or free, and the number of chunks.
    #[cfg(test)]
    pub(crate) fn slot_and_chunk_count(&self) -> (usize, usize) {
        (self.slot_count, self.chunks.len())
    }

    /// Returns the chunk and the offset in the chunk of a slot.
    #[inline]
    fn locate(index: usize) -> (usize, usize) {
        (index >> CHUNK_SIZE_LOG2, index & (CHUNK_SIZE - 1))
    }

    /// Inserts a node and returns its index.
    ///
    /// Returns an [`ArenaFullError`] (and drops the node) if the arena already contains
    /// [`I::CAPACITY`](ArenaIndex::CAPACITY) nodes.
    #[inline]
    pub fn insert(&mut self, node: Node) -> Result<NodeIndex<I>, ArenaFullError> {
        if let Some(index) = self.free_slots.pop() {
            let slot = self.slot_mut(index);
            debug_assert!(slot.is_none());
            *slot = Some(node);
            return Ok(index);
        }

        if self.slot_count >= I::CAPACITY {
            return Err(ArenaFullError::new::<I>());
        }
        let index = NodeIndex(I::from_usize(self.slot_count));
        let (chunk, offset) = Self::locate(self.slot_count);
        if chunk == self.chunks.len() {
            // Every chunk gets its full capacity at once, so pushing into it never reallocates it,
            // and the address of a slot never changes while the arena lives.
            self.chunks.push(Vec::with_capacity(CHUNK_SIZE));
        }
        let chunk = &mut self.chunks[chunk];
        debug_assert_eq!(chunk.len(), offset);
        debug_assert!(chunk.len() < chunk.capacity());
        // Moving the chunk's `Vec` (when `self.chunks` grows) does not move its buffer.
        // `Vec::push` does not reallocate when the capacity suffices, and it does not create a reference to the other
        // elements, so a node that the search holds by pointer stays valid.
        chunk.push(Some(node));
        self.slot_count += 1;
        Ok(index)
    }

    /// Returns the slot with the given index.
    ///
    /// The slot is accessed by pointer arithmetic, without creating a reference to its whole chunk,
    /// so this does not conflict with a pointer to another slot that is held by the search
    /// (see [`Self::get_ptr`]).
    ///
    /// **Panics** if the index is not below the slot count.
    #[inline]
    fn slot(&self, index: NodeIndex<I>) -> &Option<Node> {
        let index = index.as_usize();
        // A single check, instead of bounds checks for the chunk and for the offset.
        if index >= self.slot_count {
            index_out_of_bounds(index, self.slot_count);
        }
        let (chunk, offset) = Self::locate(index);
        // SAFETY: `index < slot_count`, so by the invariant of `chunks`, `chunk` is below the number of chunks and
        // `offset` is below the length of that chunk. So the pointer is in bounds of the chunk's buffer and points to
        // an initialised slot. The returned reference borrows `self`, so the slot cannot be changed while it lives.
        unsafe {
            let chunk = self.chunks.get_unchecked(chunk);
            debug_assert!(offset < chunk.len());
            &*chunk.as_ptr().add(offset)
        }
    }

    /// Returns the slot with the given index mutably.
    ///
    /// Like [`Self::slot`], this does not create a reference to the other slots of the chunk.
    ///
    /// **Panics** if the index is not below the slot count.
    #[inline]
    fn slot_mut(&mut self, index: NodeIndex<I>) -> &mut Option<Node> {
        let index = index.as_usize();
        // A single check, instead of bounds checks for the chunk and for the offset.
        if index >= self.slot_count {
            index_out_of_bounds(index, self.slot_count);
        }
        let (chunk, offset) = Self::locate(index);
        // SAFETY: `index < slot_count`, so by the invariant of `chunks`, `chunk` is below the number of chunks and
        // `offset` is below the length of that chunk. So the pointer is in bounds of the chunk's buffer and points to
        // an initialised slot. The returned reference mutably borrows `self`, so no other reference to the slot can
        // be created through the arena while it lives.
        unsafe {
            let chunk = self.chunks.get_unchecked_mut(chunk);
            debug_assert!(offset < chunk.len());
            &mut *chunk.as_mut_ptr().add(offset)
        }
    }

    /// Returns the node at the given index.
    ///
    /// **Panics** if the node was removed or taken.
    #[inline]
    pub fn get(&self, index: NodeIndex<I>) -> &Node {
        self.slot(index)
            .as_ref()
            .unwrap_or_else(|| removed_node(index.as_usize()))
    }

    /// Returns the node at the given index mutably.
    ///
    /// **Panics** if the node was removed or taken.
    #[inline]
    pub fn get_mut(&mut self, index: NodeIndex<I>) -> &mut Node {
        self.slot_mut(index)
            .as_mut()
            .unwrap_or_else(|| removed_node(index.as_usize()))
    }

    /// Returns a pointer to the node at the given index, which is not bound to a borrow of the arena.
    ///
    /// Since chunks are never reallocated, the pointer stays valid for reads while the arena is changed only by
    /// inserting nodes and by accessing, taking or removing *other* nodes.
    /// It becomes invalid when this node is taken, removed or accessed mutably (e.g. with [`Self::get_mut`]),
    /// or when the arena is reset or dropped.
    ///
    /// **Panics** if the node was removed or taken.
    #[inline]
    pub(crate) fn get_ptr(&self, index: NodeIndex<I>) -> NonNull<Node> {
        NonNull::from(self.get(index))
    }

    /// Moves the node out of its slot, keeping the slot reserved.
    ///
    /// Afterwards, the slot must be filled again with [`Self::put_back`] or released with [`Self::release`].
    #[inline]
    pub fn take(&mut self, index: NodeIndex<I>) -> Node {
        self.slot_mut(index)
            .take()
            .unwrap_or_else(|| removed_node(index.as_usize()))
    }

    /// Puts a node into a slot emptied by [`Self::take`].
    #[inline]
    pub fn put_back(&mut self, index: NodeIndex<I>, node: Node) {
        let slot = self.slot_mut(index);
        debug_assert!(slot.is_none());
        *slot = Some(node);
    }

    /// Releases a slot emptied by [`Self::take`] for reuse.
    #[inline]
    pub fn release(&mut self, index: NodeIndex<I>) {
        debug_assert!(self.slot(index).is_none());
        self.free_slots.push(index);
    }

    /// Removes the node at the given index and releases its slot for reuse.
    #[inline]
    pub fn remove(&mut self, index: NodeIndex<I>) -> Node {
        let node = self.take(index);
        self.free_slots.push(index);
        node
    }
}

impl<Node, I: ArenaIndex> Default for NodeArena<Node, I> {
    fn default() -> Self {
        Self::new()
    }
}

impl<Node, I: ArenaIndex> Reset for NodeArena<Node, I> {
    fn reset(&mut self) {
        // Keep the chunks with their capacity for reuse.
        self.chunks.iter_mut().for_each(Vec::clear);
        self.slot_count = 0;
        self.free_slots.clear();
    }
}

impl<Node, I: ArenaIndex> std::ops::Index<NodeIndex<I>> for NodeArena<Node, I> {
    type Output = Node;

    #[inline]
    fn index(&self, index: NodeIndex<I>) -> &Self::Output {
        self.get(index)
    }
}

impl<Node, I: ArenaIndex> Debug for NodeArena<Node, I> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NodeArena")
            .field("index_type", &I::NAME)
            .field("len", &self.len())
            .field("slot_count", &self.slot_count)
            .field("chunk_count", &self.chunks.len())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use crate::reset::Reset;

    use super::{ArenaFullError, ArenaIndex, CHUNK_SIZE, NodeArena, NodeIndex};

    #[test]
    fn locate() {
        let mut expected = Vec::new();
        for chunk in 0..3 {
            for offset in 0..CHUNK_SIZE {
                expected.push((chunk, offset));
            }
        }
        for (index, expected) in expected.into_iter().enumerate() {
            assert_eq!(NodeArena::<()>::locate(index), expected, "index {index}");
        }
    }

    #[test]
    fn insert_remove_reuse() {
        let mut arena = NodeArena::<_>::new();
        let count = 2 * CHUNK_SIZE + 10_000;
        let indices: Vec<_> = (0..count).map(|i| arena.insert(i).unwrap()).collect();
        assert_eq!(arena.len(), count);
        for (i, &index) in indices.iter().enumerate() {
            assert_eq!(index, NodeIndex(i as u32));
            assert_eq!(arena[index], i);
        }

        assert_eq!(arena.remove(indices[17]), 17);
        let taken = arena.take(indices[42]);
        assert_eq!(taken, 42);
        arena.release(indices[42]);
        assert_eq!(arena.len(), count - 2);

        // Released slots are reused before new slots are added.
        let a = arena.insert(100_000).unwrap();
        let b = arena.insert(100_001).unwrap();
        assert_eq!([a, b], [indices[42], indices[17]]);
        assert_eq!(arena.insert(100_002), Ok(NodeIndex(count as u32)));

        let taken = arena.take(indices[5]);
        arena.put_back(indices[5], taken + 1);
        assert_eq!(arena[indices[5]], 6);
        *arena.get_mut(indices[6]) += 1;
        assert_eq!(arena[indices[6]], 7);

        let chunk_capacities: Vec<_> = arena.chunks.iter().map(Vec::capacity).collect();
        arena.reset();
        assert!(arena.is_empty());
        assert_eq!(arena.insert(5), Ok(NodeIndex(0)));
        assert_eq!(
            arena.chunks.iter().map(Vec::capacity).collect::<Vec<_>>(),
            chunk_capacities
        );
    }

    #[test]
    fn capacities() {
        assert_eq!(<u16 as ArenaIndex>::CAPACITY, 65_535);
        assert_eq!(<u32 as ArenaIndex>::CAPACITY, 4_294_967_295);
        assert_eq!(<u64 as ArenaIndex>::CAPACITY, usize::MAX);
        assert_eq!(<u32 as ArenaIndex>::NAME, "u32");
    }

    /// A full arena returns an error instead of panicking, and accepts nodes again once a slot is free.
    #[test]
    #[cfg_attr(miri, ignore = "inserts 65535 nodes, too slow for Miri")]
    fn full_arena() {
        let mut arena = NodeArena::<usize, u16>::new();
        let capacity = <u16 as ArenaIndex>::CAPACITY;
        let indices: Vec<_> = (0..capacity).map(|i| arena.insert(i).unwrap()).collect();
        assert_eq!(arena.len(), capacity);
        assert_eq!(indices.last(), Some(&NodeIndex(u16::MAX - 1)));

        let error = arena.insert(capacity).unwrap_err();
        assert_eq!(
            error,
            ArenaFullError {
                capacity: 65_535,
                index_type: "u16"
            }
        );
        assert_eq!(
            error.to_string(),
            "the A* node arena is full: it can hold at most 65535 nodes with u16 node indices"
        );
        assert_eq!(arena.len(), capacity);

        assert_eq!(arena.remove(indices[7]), 7);
        assert_eq!(arena.insert(capacity), Ok(indices[7]));
        assert!(arena.insert(capacity + 1).is_err());

        arena.reset();
        assert_eq!(arena.insert(1), Ok(NodeIndex(0)));
    }

    /// An index that is not below the slot count panics instead of reading out of bounds,
    /// also if its chunk still exists after a reset.
    #[test]
    #[should_panic(expected = "node index 3 is out of bounds (the arena has 1 slots)")]
    fn get_out_of_bounds() {
        let mut arena = NodeArena::<_>::new();
        let indices: Vec<_> = (0..5).map(|i| arena.insert(i).unwrap()).collect();
        arena.reset();
        arena.insert(0).unwrap();
        let _ = arena[indices[3]];
    }

    #[test]
    #[should_panic(expected = "node 0 was removed from the arena")]
    fn get_removed() {
        let mut arena = NodeArena::<_>::new();
        let index = arena.insert(1).unwrap();
        arena.remove(index);
        let _ = arena[index];
    }
}
