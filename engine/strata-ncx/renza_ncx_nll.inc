namespace renza_ncx {

// NLL needs the entire unpenalized row, not pick()'s sampling shortlist.
void copy_logits(Handle& h, float* row) {
    CK(cudaMemcpyAsync(row, h.e.d_logits, VOCAB * sizeof(float), cudaMemcpyDeviceToHost, h.e.st));
    CK(cudaStreamSynchronize(h.e.st));
}

} // namespace renza_ncx
