// Stock v0.12.0 forward host owner excerpts (first-row copy remains shared).
bool GlmForward::settle_at_stock(int64_t pos, std::string& err) {
    if (pos == kda_end_ || (pos == 0 && kda_end_ < 0)) return true;
    if (kda_first_ && pos > 0 && pos == kda_first_pos_) {
        if (!first_row_back(err)) return false;
        kda_end_ = pos;
        kda_first_pos_ = -1;
        return true;
    }
    err = "glm5next: the recurrent state stands at position " + std::to_string(kda_end_) + ", not " +
          std::to_string(pos);
    return false;
}
bool GlmForward::running_state_stock(int64_t pos, bool save, core::RunningState& state, std::string& err) {
    if (!drafts_) return true;
    const int row = save && pos > 0 ? mtp_keep_row(pos - 1) : 0;
    if (row < 0) {
        err = "glm5next: the checkpoint has no predecessor hidden for its drafter";
        return false;
    }
    const int32_t head[2] = {1, save && pos > 0 ? mtp_prev_n_sel_[row] : 0};
    state.head.resize(sizeof head);
    if (save) std::memcpy(state.head.data(), head, sizeof head);
    state.regions.push_back({mtp_prev_h_ + (size_t) row * geo_.n_embd, (size_t) geo_.n_embd * sizeof(float)});
    state.regions.push_back({mtp_prev_ids_ + (size_t) row * mtp_sel_stride_, (size_t) mtp_sel_stride_ * sizeof(int32_t)});
    return true;
}
bool GlmForward::restored_stock(int64_t pos, const uint8_t* head, std::string& err) {
    int32_t saved[2]{};
    if (drafts_) {
        if (head) std::memcpy(saved, head, sizeof saved);
        if (!head || saved[0] != 1 || saved[1] < 0 || saved[1] > mtp_sel_stride_ ||
            (pos > 0 && saved[1] == 0) || (pos == 0 && saved[1] != 0)) {
            err = "glm5next: invalid drafter checkpoint";
            return false;
        }
    }
    kda_end_ = pos;
    kda_first_pos_ = -1;
    mtp_keep_ = drafts_ && pos > 0 ? 1 : 0;
    mtp_prev_pos_ = mtp_keep_ ? pos - 1 : -1;
    mtp_prev_n_sel_[0] = saved[1];
    mtp_prev_n_sel_[1] = 0;
    return true;
}
bool GlmForward::begin_recurrent_window_stock(int64_t pos,int n_tokens,std::string& err){
    if (kda_first_ && pos > 0 && pos != kda_end_ && pos == kda_first_pos_ && !first_row_back(err)) return false;
    kda_first_pos_ = kda_first_ && n_tokens > 1 && n_tokens <= kExpertRows ? pos + 1 : -1;
    kda_end_ = pos + n_tokens;
    return true;
}
