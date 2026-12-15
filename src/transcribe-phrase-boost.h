// transcribe-phrase-boost.h - token-level phrase boosting for greedy
// transducer decoders and CTC beam search.
//
// The caller's vocabulary terms, tokenized, become an Aho-Corasick automaton
// over token ids. A decoder keeps an automaton state per hypothesis and adds
// to every candidate token the score that emitting it would earn:
//
//   - a token that extends the current partial match earns its piece's bonus;
//   - a token that breaks it gives back what the unfinished match earned and
//     may start a new match through the failure links;
//   - a completed term keeps its bonus, so later tokens never take it back.
//     A term completed only as the tail of a longer, still unfinished match
//     ("York City" inside "New York City") is not kept when that match
//     breaks.
//
// The blank token never moves the automaton and is never adjusted. With no
// terms the decoder skips every call, so unbiased decoding stays bit-exact.
// This is shallow fusion with a boosting tree (as in icefall's ContextGraph
// and NeMo's phrase boosting).

#pragma once

#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

namespace transcribe {

class PhraseBoost {
  public:
    // Builds the automaton for a greedy decoder. Empty phrases are ignored;
    // duplicates merge. `score` is in logit units (natural log), applied per
    // matched token after a term's first one: the first piece is often a
    // short, common word start, and a bonus there rewrites ordinary words. A
    // term is completed once the model has begun it, and nothing is started
    // for it.
    void build(const std::vector<std::vector<int32_t>> & phrases, float score);

    // Builds the automaton with NeMo's depth-scaled scores, for a beam
    // search: a term's first piece earns `alpha`, its k-th later piece
    // (k = 1, 2, ...) earns alpha * (2 + ln(k + 1)). A bonus on the first
    // piece lets a term start where the model is unsure, and the growing
    // bonus lets a long term outweigh a common word that sounds the same
    // ("Kaliko" for "calico"). A beam keeps the model's own reading next to
    // the term, so a term the audio does not finish gives the bonus back and
    // loses.
    void build_depth_scaled(const std::vector<std::vector<int32_t>> & phrases, float alpha);

    bool empty() const { return nodes_.size() <= 1; }

    static constexpr int root = 0;

    // The state after emitting `token` from `state`.
    int next(int state, int32_t token) const;

    // Adds to logits[0, n) the score each non-blank token would earn from
    // `state`. Tokens outside [0, n) in the automaton are ignored.
    void apply(int state, float * logits, int n, int32_t blank) const;

    // The score emitting `token` from `state` earns (what apply adds to it).
    float delta(int state, int32_t token) const;

    // The score a hypothesis that stops at `state` earns: an unfinished
    // match gives back what it had not locked.
    float finish(int state) const {
        const Node & n = nodes_[static_cast<size_t>(state)];
        return n.locked - n.earned;
    }

    struct Edge {
        int32_t token;
        int     target;
        float   delta;
    };

    // Every token with a transition out of `state` other than back to the
    // root, the failure chain resolved, in token order.
    const std::vector<Edge> & edges(int state) const { return edges_[static_cast<size_t>(state)]; }

  private:
    struct Node {
        std::vector<std::pair<int32_t, int>> children;       // sorted by token
        int                                  fail   = 0;
        float                                earned = 0.0f;  // bonus a partial match to here has collected
        float                                locked = 0.0f;  // part of `earned` that completed terms keep
    };

    // A term's first piece earns `first`; its k-th later piece earns
    // `score + depth_log * ln(k + 1)`.
    void build_scored(const std::vector<std::vector<int32_t>> & phrases, float first, float score, float depth_log);

    int child(int state, int32_t token) const;

    std::vector<Node>              nodes_;
    std::vector<std::vector<Edge>> edges_;  // per state, sorted by token
};

// CTC decoding with vocabulary terms: a prefix beam search with the
// automaton fused in. Decoders use it only for runs that carry terms;
// without terms they keep the greedy collapse, bit-exact.
//
// Each hypothesis is a token prefix with the two CTC prefix probabilities
// (ending in blank, ending in its last token) and its automaton state; it is
// ranked by log P(prefix) plus the bonus the automaton has given it. Two
// rules keep a bonus from outliving the term it was paid for:
//
//   - during speech (a frame whose blank probability is under one half), a
//     hypothesis that takes blank in the middle of a term gives back the
//     unfinished part, so a term cannot hold its bonus by going quiet while
//     the model goes on hearing other words;
//   - besides the `beam` best by boosted score, the beam keeps the `beam`
//     best counting only completed terms, so the model's own reading is
//     still there when a term falls apart.
//
// The result is the best hypothesis once unfinished matches give their
// bonus back.
class CtcBeam {
  public:
    struct Emission {
        int32_t token;     // the token written
        int     frame;     // the frame it was first written on
        float   log_prob;  // the model's own log-probability for `token` there
    };

    CtcBeam(const PhraseBoost & boost, int32_t blank, int beam);

    // Consumes one frame of log-probabilities over [0, n).
    void step(const float * log_probs, int n, int frame);

    // Ends the input and picks the best hypothesis.
    void finish();

    // The best hypothesis's tokens, in order (after finish).
    const std::vector<Emission> & emissions() const { return done_; }

  private:
    // Token prefixes form a tree shared by all hypotheses; a prefix is its
    // node's index, so equal prefixes merge by index.
    struct Node {
        Emission emission;
        int      parent;
    };

    struct Hyp {
        int   node  = -1;  // -1: the empty prefix
        float pb    = 0.0f;
        float pnb   = 0.0f;
        float bonus = 0.0f;
        int   state = PhraseBoost::root;

        float total() const;
    };

    int child(int parent, const Emission & e);

    const PhraseBoost &               boost_;
    int32_t                           blank_;
    int                               beam_;
    std::vector<Node>                 nodes_;
    std::unordered_map<uint64_t, int> children_;
    std::vector<Hyp>                  hyps_;
    std::vector<Emission>             done_;
    std::vector<int32_t>              top_;
    std::vector<int32_t>              cands_;
};

// Beam width and depth-scaled `alpha` for CTC vocabulary boosting: NeMo's
// formula at alpha 2 (see docs/prompting.md for the measurements).
constexpr int   kCtcBoostBeam  = 4;
constexpr float kCtcBoostAlpha = 2.0f;

// Runs CtcBeam over T frames of row-major log-probabilities [T, n].
std::vector<CtcBeam::Emission> ctc_beam_decode(const float *       log_probs,
                                               int                 T,
                                               int                 n,
                                               int32_t             blank,
                                               const PhraseBoost & boost,
                                               int                 beam = kCtcBoostBeam);

}  // namespace transcribe
