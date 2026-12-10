// Ends a depth: makes the next-ray queue's count the current one, clears
// the next-ray, shadow and classification queues for the next depth, and
// rewrites the indirect-dispatch arguments. The host then exchanges the two
// ray buffers' bindings, so no ray is copied. Always runs, since
// queue_counters.current.count must reach 0 for a depth with no surviving
// rays.
@compute @workgroup_size(1)
fn reset_next_ray_queue() {
    let next_count = next_ray_count();
    atomicStore(&queue_counters.current.count, next_count);
    atomicStore(&queue_counters.next.count, 0u);
    atomicStore(&queue_counters.next.overflow, 0u);
    reset_shadow_queue_count();
    reset_classification_queue_counts();
    write_queue_dispatch_args();
}
