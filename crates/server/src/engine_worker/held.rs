//! A value at a fixed address that a generation may borrow for as long as its job lives.

use std::ptr::NonNull;

/// Owns a `T` on the heap. [`Held::get`] lends it for a lifetime the caller chooses: the job's
/// generation ([`engine::spec::Gen`]) borrows its prompt, its image rows and its cancel flag,
/// and lives in the same struct as their owner.
pub(super) struct Held<T>(NonNull<T>);

impl<T> Held<T> {
    pub(super) fn new(v: T) -> Held<T> {
        Held(NonNull::from(Box::leak(Box::new(v))))
    }

    /// # Safety
    /// Nothing may use the reference once this `Held` is dropped (a struct that holds both
    /// declares the borrower first: fields are dropped in order).
    pub(super) unsafe fn get<'x>(&self) -> &'x T {
        // SAFETY: the box lives until `self` is dropped; the caller keeps to the rule above
        unsafe { &*self.0.as_ptr() }
    }
}

impl<T> Drop for Held<T> {
    fn drop(&mut self) {
        // SAFETY: made by `Box::leak` in `new`, dropped once
        drop(unsafe { Box::from_raw(self.0.as_ptr()) });
    }
}
