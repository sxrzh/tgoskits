//! JBD2-aware block device facade.

use alloc::{boxed::Box, vec::Vec};

use log::{error, trace, warn};

use super::{cached_device::BlockDev, traits::BlockDevice};
use crate::{
    bmalloc::AbsoluteBN,
    config::{BLOCK_SIZE, JBD2_BUFFER_MAX},
    disknode::Ext4Timestamp,
    error::{Errno, Ext4Error, Ext4Result},
    jbd2::{
        jbd2::ReplayStatus,
        jbdstruct::{JBD2DEVSYSTEM, Jbd2Update, JournalSuperBllockS},
    },
};

/// Runtime state of the journal proxy.
pub enum Jbd2RunState {
    Commit,
    Replay,
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;

    struct MemBlockDev {
        data: Vec<u8>,
    }

    impl MemBlockDev {
        fn new(blocks: usize) -> Self {
            Self {
                data: vec![0; blocks * BLOCK_SIZE],
            }
        }
    }

    impl BlockDevice for MemBlockDev {
        fn read(&mut self, buffer: &mut [u8], block_id: AbsoluteBN, _count: u32) -> Ext4Result<()> {
            let start = block_id.as_usize()? * BLOCK_SIZE;
            let end = start + buffer.len();
            buffer.copy_from_slice(&self.data[start..end]);
            Ok(())
        }

        fn write(&mut self, buffer: &[u8], block_id: AbsoluteBN, _count: u32) -> Ext4Result<()> {
            let start = block_id.as_usize()? * BLOCK_SIZE;
            let end = start + buffer.len();
            self.data[start..end].copy_from_slice(buffer);
            Ok(())
        }

        fn open(&mut self) -> Ext4Result<()> {
            Ok(())
        }

        fn close(&mut self) -> Ext4Result<()> {
            Ok(())
        }

        fn total_blocks(&self) -> u64 {
            (self.data.len() / BLOCK_SIZE) as u64
        }

        fn block_size(&self) -> u32 {
            BLOCK_SIZE as u32
        }

        fn current_time(&self) -> Ext4Result<Ext4Timestamp> {
            Ok(Ext4Timestamp::new(0, 0))
        }
    }

    #[test]
    fn auto_commit_invalidates_stale_block_cache() {
        let mut dev = Jbd2Dev::initial_jbd2dev(0, MemBlockDev::new(256), true);
        dev.set_journal_superblock(JournalSuperBllockS::default(), AbsoluteBN::new(128));

        let target = AbsoluteBN::new(10);
        dev.read_block(target).expect("prime target cache");
        assert_eq!(dev.buffer()[0], 0);

        let count = (JBD2_BUFFER_MAX + 1) as u32;
        let mut updates = vec![0u8; count as usize * BLOCK_SIZE];
        for idx in 0..count as usize {
            updates[idx * BLOCK_SIZE] = (idx + 1) as u8;
        }

        dev.write_blocks(&updates, target, count, true)
            .expect("queue metadata updates");

        dev.read_block(target)
            .expect("read target after auto commit");
        assert_eq!(dev.buffer()[0], 1);
    }

    #[test]
    fn read_blocks_overlays_uncommitted_journal_updates() {
        let mut dev = Jbd2Dev::initial_jbd2dev(0, MemBlockDev::new(64), true);
        dev.set_journal_superblock(JournalSuperBllockS::default(), AbsoluteBN::new(32));

        let blk_a = AbsoluteBN::new(10);
        let blk_b = AbsoluteBN::new(11);
        let mut data_a = [0u8; BLOCK_SIZE];
        data_a[0] = 0xAA;
        dev.write_blocks(&data_a, blk_a, 1, true)
            .expect("queue blk_a");

        // Simulate inode/bitmap RMW reading blk_a via read_blocks before commit.
        let mut readback = [0u8; BLOCK_SIZE];
        dev.read_blocks(&mut readback, blk_a, 1)
            .expect("read_blocks blk_a");
        assert_eq!(readback[0], 0xAA);
        readback[256] = 0xBB;
        dev.write_blocks(&readback, blk_a, 1, true)
            .expect("update blk_a");

        let mut data_b = [0u8; BLOCK_SIZE];
        data_b[0] = 0xCC;
        dev.write_blocks(&data_b, blk_b, 1, true)
            .expect("queue blk_b");

        // Multi-block read_blocks must overlay both uncommitted blocks and leave
        // any oversized tail untouched.
        let mut span = vec![0xEEu8; 3 * BLOCK_SIZE];
        dev.read_blocks(&mut span, blk_a, 2)
            .expect("read_blocks span");
        assert_eq!(span[0], 0xAA);
        assert_eq!(span[256], 0xBB);
        assert_eq!(span[BLOCK_SIZE], 0xCC);
        assert_eq!(span[2 * BLOCK_SIZE], 0xEE);
    }

    #[test]
    fn auto_commit_uses_fragmented_journal_mapping_and_replays() {
        let mut dev = Jbd2Dev::initial_jbd2dev(0, MemBlockDev::new(256), true);
        // Mirror the fragmented journal inode layout seen on SG2002 rootfs.ext4:
        // logical 0..=9 -> phys 20..=29, logical 10..=24 -> phys 40..=54.
        // Physical block 30 sits in the hole right after logical block 9 (where
        // a buggy `start_block + 10` auto-commit would write payload #8).
        let mut journal_blocks: Vec<AbsoluteBN> = (20..=29).map(AbsoluteBN::new).collect();
        journal_blocks.extend((40..=54).map(AbsoluteBN::new));
        let mut j_sb = JournalSuperBllockS::default();
        j_sb.s_maxlen = journal_blocks.len() as u32;
        dev.set_journal_superblock_with_mapping(j_sb, journal_blocks.clone())
            .expect("install fragmented journal mapping");

        // Seed canary data in physical block 30 (outside the journal mapping).
        let mut canary = [0u8; BLOCK_SIZE];
        canary[0] = 0x5A;
        dev.inner
            .device_mut()
            .write(&canary, AbsoluteBN::new(30), 1)
            .expect("seed canary block 30");

        // Queue JBD2_BUFFER_MAX + 1 metadata blocks so auto-commit fires and
        // spills into the second journal extent (logical 10..=12 -> phys 40..=42).
        let base_blk = AbsoluteBN::new(100);
        let first_block = AbsoluteBN::new(100);
        let mut first_data = [0u8; BLOCK_SIZE];
        first_data[0] = 0xA5;
        dev.write_blocks(&first_data, first_block, 1, true)
            .expect("queue first target block");
        for idx in 1..=JBD2_BUFFER_MAX {
            let mut b = [0u8; BLOCK_SIZE];
            b[0] = (idx + 1) as u8;
            dev.write_blocks(&b, base_blk.checked_add(idx as u32).unwrap(), 1, true)
                .expect("queue target block");
        }

        // Physical block 30 must remain untouched by the fragmented journal write.
        let mut got_canary = [0u8; BLOCK_SIZE];
        dev.inner
            .device_mut()
            .read(&mut got_canary, AbsoluteBN::new(30), 1)
            .expect("read canary block 30");
        assert_eq!(got_canary[0], 0x5A);

        // Simulate a crash right after the auto-committed transaction wrote its
        // commit block (before s_start was reset to 0 and before home blocks
        // were checkpointed) and verify fragmented journal replay recovers it.
        let zero_blk = [0u8; BLOCK_SIZE];
        for idx in 0..JBD2_BUFFER_MAX {
            dev.inner
                .device_mut()
                .write(&zero_blk, base_blk.checked_add(idx as u32).unwrap(), 1)
                .expect("simulate uncheckpointed home block");
        }
        {
            let sys = dev.system.as_mut().unwrap();
            sys.jbd2_super_block.s_start = sys.jbd2_super_block.s_first;
            sys.jbd2_super_block.s_sequence = 1;
            sys.write_journal_superblock_with_mapping(dev.inner.device_mut(), &journal_blocks);
        }
        assert_eq!(dev.journal_replay_checked(), ReplayStatus::Complete);

        let mut replayed = [0u8; BLOCK_SIZE];
        dev.inner
            .device_mut()
            .read(&mut replayed, first_block, 1)
            .expect("read replayed first block");
        assert_eq!(replayed[0], 0xA5);
        for idx in 1..JBD2_BUFFER_MAX {
            let mut got = [0u8; BLOCK_SIZE];
            dev.inner
                .device_mut()
                .read(&mut got, base_blk.checked_add(idx as u32).unwrap(), 1)
                .expect("read replayed block");
            assert_eq!(got[0], (idx + 1) as u8);
        }
    }
}

/// Block device proxy that optionally routes metadata writes through JBD2.
pub struct Jbd2Dev<B: BlockDevice> {
    _mode: u8,
    inner: BlockDev<B>,
    journal_use: bool,
    _state: Jbd2RunState,
    system: Option<JBD2DEVSYSTEM>,
    journal_blocks: Vec<AbsoluteBN>,
}

impl<B: BlockDevice> Jbd2Dev<B> {
    fn enqueue_journal_update(
        system: &mut JBD2DEVSYSTEM,
        raw_dev: &mut B,
        journal_blocks: &[AbsoluteBN],
        update: Jbd2Update,
    ) -> Ext4Result<bool> {
        if let Some(existing) = system
            .commit_queue
            .iter_mut()
            .find(|queued| queued.0 == update.0)
        {
            *existing = update;
            return Ok(false);
        }

        let mut committed = false;
        if system.commit_queue.len() >= JBD2_BUFFER_MAX {
            system.commit_transaction_with_mapping(raw_dev, journal_blocks)?;
            committed = true;
        }

        system.commit_queue.push(update);
        Ok(committed)
    }

    fn make_system(
        super_block: JournalSuperBllockS,
        journal_start_block: AbsoluteBN,
    ) -> JBD2DEVSYSTEM {
        JBD2DEVSYSTEM {
            start_block: journal_start_block,
            max_len: super_block.s_maxlen,
            head: 0,
            sequence: super_block.s_sequence,
            jbd2_super_block: super_block,
            commit_queue: Vec::new(),
        }
    }

    /// Creates a new JBD2 block device proxy.
    pub fn initial_jbd2dev(_mode: u8, block_dev: B, use_journal: bool) -> Self {
        let block_dev = BlockDev::new(block_dev);
        Self {
            _mode,
            inner: block_dev,
            journal_use: use_journal,
            _state: Jbd2RunState::Commit,
            system: None,
            journal_blocks: Vec::new(),
        }
    }

    pub fn into_inner(self) -> B {
        self.inner.into_inner()
    }

    /// Returns whether journal support is enabled.
    pub fn is_use_journal(&self) -> bool {
        self.journal_use
    }

    /// Returns the current journal transaction sequence if journal is active.
    pub fn journal_sequence(&self) -> Option<u32> {
        self.system.as_ref().map(|s| s.sequence)
    }

    /// Replays the journal if the proxy is configured to use it.
    pub fn journal_replay(&mut self) {
        let _ = self.journal_replay_checked();
    }

    /// Replays the journal if JBD2 state is available.
    ///
    /// Returning `Incomplete` here is intentionally conservative: callers that
    /// need recovery correctness should abort rather than continue with direct
    /// writes when the filesystem advertises a journal but no journal state was
    /// installed.
    pub(crate) fn journal_replay_checked(&mut self) -> ReplayStatus {
        if !self.journal_use {
            warn!("journal replay requested while journaling is disabled");
            return ReplayStatus::Complete;
        }

        let Some(jbd_sys) = self.system.as_mut() else {
            error!("journal replay requested before JBD2 state was initialized");
            return ReplayStatus::Incomplete;
        };

        let status = jbd_sys.replay_with_mapping(self.inner.device_mut(), &self.journal_blocks);
        if self.inner.invalidate_cache().is_err() {
            return ReplayStatus::Incomplete;
        }
        status
    }

    /// Enables or disables journal use at runtime.
    pub fn set_journal_use(&mut self, use_journal: bool) {
        self.journal_use = use_journal;
    }

    /// Installs the journal superblock so JBD2 state can be initialized lazily.
    pub fn set_journal_superblock(
        &mut self,
        super_block: JournalSuperBllockS,
        journal_start_block: AbsoluteBN,
    ) {
        self.journal_blocks.clear();
        self.system = Some(Self::make_system(super_block, journal_start_block));
    }

    pub(crate) fn set_journal_superblock_with_mapping(
        &mut self,
        super_block: JournalSuperBllockS,
        journal_blocks: Vec<AbsoluteBN>,
    ) -> Ext4Result<()> {
        let Some(&journal_start_block) = journal_blocks.first() else {
            self.journal_blocks.clear();
            self.system = None;
            return Err(Ext4Error::corrupted());
        };
        self.journal_blocks = journal_blocks;
        self.system = Some(Self::make_system(super_block, journal_start_block));
        Ok(())
    }

    /// Zeroes `count` consecutive device blocks starting at `start`.
    ///
    /// Unlike a per-block `write_block` loop, this coalesces the zero fill into
    /// chunked multi-block writes (`CHUNK` blocks per device I/O). On a
    /// low-IOPS device each device call costs a full IOP regardless of transfer
    /// size, so batching `count` single-block writes into `ceil(count/CHUNK)`
    /// multi-block writes cuts the IOP cost by up to `CHUNK`× — the dominant
    /// mkfs win (journal + inode-table initialization).
    ///
    /// Writes go through the inner cached device's `write_blocks` so overlapping
    /// cache entries stay coherent. The journal is bypassed (raw area init).
    pub fn zero_blocks(&mut self, start: AbsoluteBN, count: u32) -> Ext4Result<()> {
        if count == 0 {
            return Ok(());
        }
        /// Blocks zeroed per device I/O. 256 × 4 KiB = 1 MiB, bounded memory.
        const CHUNK: u32 = 256;
        let buf = alloc::vec![0u8; BLOCK_SIZE * CHUNK as usize];
        let mut remaining = count;
        let mut cur = start;
        while remaining > 0 {
            let n = remaining.min(CHUNK);
            let bytes = BLOCK_SIZE * n as usize;
            self.inner.write_blocks(&buf[..bytes], cur, n)?;
            cur = cur.checked_add(n)?;
            remaining -= n;
        }
        Ok(())
    }

    /// Commits all buffered journal transactions during unmount.
    pub fn umount_commit(&mut self) {
        if !self.journal_use {
            trace!("Journal disabled, skip commit");
            return;
        }

        if let Some(system) = self.system.as_mut() {
            match system
                .commit_transaction_with_mapping(self.inner.device_mut(), &self.journal_blocks)
            {
                Ok(true) => {
                    if let Err(err) = self.inner.invalidate_cache() {
                        error!("invalidate_cache failed during umount commit: {err}");
                    }
                }
                Ok(false) => {}
                Err(err) => {
                    error!("journal transaction commit failed: {err}");
                }
            }
        } else {
            trace!("Journal enabled but system uninitialized, skip commit");
        }
    }

    /// Writes the current internal block buffer.
    pub fn write_block(&mut self, block_id: AbsoluteBN, is_metadata: bool) -> Ext4Result<()> {
        if !self.journal_use || !is_metadata {
            return self.inner.write_block(block_id);
        }

        let meta_vec = self.inner.buffer();
        let mut new_buf = Box::new([0; BLOCK_SIZE]);
        new_buf[..].copy_from_slice(meta_vec);
        let updates = Jbd2Update(block_id, new_buf);

        let Some(system) = self.system.as_mut() else {
            error!(
                "journal is enabled but JBD2 state is not initialized; writing block {block_id} \
                 directly"
            );
            return self.inner.write_block(block_id);
        };
        let raw_dev = self.inner.device_mut();

        let committed =
            Self::enqueue_journal_update(system, raw_dev, &self.journal_blocks, updates)?;
        if committed {
            let _ = self.inner.invalidate_cache();
        }
        trace!("[JBD2 buffer] queued metadata block {block_id}");
        Ok(())
    }

    /// Reads one block through the cached inner device.
    pub fn read_block(&mut self, block_id: AbsoluteBN) -> Ext4Result<()> {
        if self.journal_use
            && let Some(system) = self.system.as_ref()
            && let Some(update) = system
                .commit_queue
                .iter()
                .rev()
                .find(|queued| queued.0 == block_id)
        {
            self.inner.cache_clean_block(block_id, &update.1)?;
            return Ok(());
        }

        self.inner.read_block(block_id)
    }

    /// Returns the cached block buffer.
    pub fn buffer(&self) -> &[u8] {
        self.inner.buffer()
    }

    /// Returns the cached block buffer mutably.
    pub fn buffer_mut(&mut self) -> &mut [u8] {
        self.inner.buffer_mut()
    }

    /// Reads multiple blocks directly, overlaying any uncommitted journal
    /// updates visible in the running transaction (matching upstream #2525).
    pub fn read_blocks(
        &mut self,
        buf: &mut [u8],
        block_id: AbsoluteBN,
        count: u32,
    ) -> Ext4Result<()> {
        let required = (count as usize)
            .checked_mul(BLOCK_SIZE)
            .ok_or_else(|| Ext4Error::from(Errno::EOVERFLOW))?;
        if buf.len() < required {
            return Err(Ext4Error::buffer_too_small(buf.len(), required));
        }
        if !self.journal_use || count == 0 {
            return self.inner.read_blocks(buf, block_id, count);
        }

        // Single-block inode/bitmap RMW fast path: copy the newest queued
        // journal image directly without issuing a stale disk read.
        if count == 1
            && buf.len() == BLOCK_SIZE
            && let Some(system) = self.system.as_ref()
            && let Some(update) = system
                .commit_queue
                .iter()
                .rev()
                .find(|queued| queued.0 == block_id)
        {
            buf.copy_from_slice(&update.1[..]);
            return Ok(());
        }

        self.inner.read_blocks(buf, block_id, count)?;

        if let Some(system) = self.system.as_ref()
            && !system.commit_queue.is_empty()
        {
            for i in 0..count {
                let target = block_id.checked_add(i)?;
                if let Some(update) = system
                    .commit_queue
                    .iter()
                    .rev()
                    .find(|queued| queued.0 == target)
                {
                    let off = (i as usize) * BLOCK_SIZE;
                    buf[off..off + BLOCK_SIZE].copy_from_slice(&update.1[..]);
                }
            }
        }

        Ok(())
    }

    /// Writes multiple blocks, optionally journaling metadata buffers.
    pub fn write_blocks(
        &mut self,
        buf: &[u8],
        block_id: AbsoluteBN,
        count: u32,
        is_metadata: bool,
    ) -> Ext4Result<()> {
        if !self.journal_use || !is_metadata {
            return self.inner.write_blocks(buf, block_id, count);
        }

        let Some(system) = self.system.as_mut() else {
            error!(
                "journal is enabled but JBD2 state is not initialized; writing {count} block(s) \
                 starting at {block_id} directly"
            );
            return self.inner.write_blocks(buf, block_id, count);
        };
        let raw_dev = self.inner.device_mut();
        let required = count as usize * BLOCK_SIZE;
        if buf.len() < required {
            return Err(Ext4Error::buffer_too_small(buf.len(), required));
        }

        let mut committed_any = false;
        let journal_blocks = &self.journal_blocks;
        for i in 0..count {
            let off = (i as usize) * BLOCK_SIZE;
            let mut boxbuf = Box::new([0; BLOCK_SIZE]);
            boxbuf[..].copy_from_slice(&buf[off..off + BLOCK_SIZE]);
            let updates = Jbd2Update(block_id.checked_add(i)?, boxbuf);

            committed_any |= Self::enqueue_journal_update(system, raw_dev, journal_blocks, updates)?;
        }
        if committed_any {
            let _ = self.inner.invalidate_cache();
        }

        Ok(())
    }

    /// Flushes the inner cached device.
    pub fn cantflush(&mut self) -> Ext4Result<()> {
        self.inner.flush()
    }

    /// Flushes dirty cached blocks then drops all cached entries.
    ///
    /// Used during mkfs before re-initializing a region from scratch, so that
    /// stale cached copies of soon-to-be-rewritten blocks (e.g. group-0
    /// bitmaps read earlier for descriptor checksumming) cannot shadow the
    /// fresh on-disk data. The `BlockDev` cache does not invalidate duplicate
    /// entries on `write_block`, so without this a batched zero-fill that does
    /// not churn the cache can leave stale entries that cause later checksum
    /// mismatches.
    pub fn invalidate_block_cache(&mut self) -> Ext4Result<()> {
        self.inner.invalidate_cache()
    }

    /// Returns the total number of device blocks.
    pub fn total_blocks(&self) -> u64 {
        self.inner.total_blocks()
    }

    /// Returns the underlying device block size.
    pub fn block_size(&self) -> u32 {
        self.inner.block_size()
    }

    /// Returns the current timestamp from the underlying device.
    pub fn current_time(&self) -> Ext4Result<Ext4Timestamp> {
        self.inner._device().current_time()
    }
}
