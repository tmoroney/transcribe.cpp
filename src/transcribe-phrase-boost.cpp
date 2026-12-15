// transcribe-phrase-boost.cpp - see transcribe-phrase-boost.h.

#include "transcribe-phrase-boost.h"

#include <algorithm>
#include <cmath>
#include <deque>
#include <limits>

namespace transcribe {

namespace {

bool by_token(const PhraseBoost::Edge & e, int32_t token) {
    return e.token < token;
}

}  // namespace

int PhraseBoost::child(int state, int32_t token) const {
    const auto & c  = nodes_[static_cast<size_t>(state)].children;
    const auto   it = std::lower_bound(c.begin(), c.end(), token,
                                       [](const std::pair<int32_t, int> & p, int32_t t) { return p.first < t; });
    return (it != c.end() && it->first == token) ? it->second : -1;
}

void PhraseBoost::build(const std::vector<std::vector<int32_t>> & phrases, float score) {
    build_scored(phrases, 0.0f, score, 0.0f);
}

void PhraseBoost::build_depth_scaled(const std::vector<std::vector<int32_t>> & phrases, float alpha) {
    build_scored(phrases, alpha, 2.0f * alpha, alpha);
}

void PhraseBoost::build_scored(const std::vector<std::vector<int32_t>> & phrases,
                               float                                     first,
                               float                                     score,
                               float                                     depth_log) {
    nodes_.assign(1, Node{});
    edges_.clear();
    std::vector<bool> end(1, false);

    // The trie: one node per distinct token prefix.
    for (const std::vector<int32_t> & phrase : phrases) {
        if (phrase.empty()) {
            continue;
        }
        int    state = root;
        size_t depth = 0;
        for (const int32_t token : phrase) {
            int next = child(state, token);
            if (next < 0) {
                next = static_cast<int>(nodes_.size());
                Node node;
                node.earned = nodes_[static_cast<size_t>(state)].earned +
                              (state == root ? first : score + depth_log * std::log(static_cast<float>(depth) + 1.0f));
                nodes_.push_back(node);
                end.push_back(false);
                auto & c = nodes_[static_cast<size_t>(state)].children;
                c.insert(std::lower_bound(c.begin(), c.end(), std::make_pair(token, -1)), std::make_pair(token, next));
            }
            state = next;
            ++depth;
        }
        end[static_cast<size_t>(state)] = true;
    }

    // Failure links and kept bonuses, breadth first so a node's parent and
    // its failure target are always finished before it.
    std::deque<int> queue;
    for (const auto & [token, c] : nodes_[root].children) {
        nodes_[static_cast<size_t>(c)].fail = root;
        nodes_[static_cast<size_t>(c)].locked =
            end[static_cast<size_t>(c)] ? nodes_[static_cast<size_t>(c)].earned : 0.0f;
        queue.push_back(c);
    }
    while (!queue.empty()) {
        const int u = queue.front();
        queue.pop_front();
        for (const auto & [token, v] : nodes_[static_cast<size_t>(u)].children) {
            int f = nodes_[static_cast<size_t>(u)].fail;
            while (f != root && child(f, token) < 0) {
                f = nodes_[static_cast<size_t>(f)].fail;
            }
            const int target                      = child(f, token);
            nodes_[static_cast<size_t>(v)].fail   = (target >= 0 && target != v) ? target : root;
            nodes_[static_cast<size_t>(v)].locked = end[static_cast<size_t>(v)] ?
                                                        nodes_[static_cast<size_t>(v)].earned :
                                                        nodes_[static_cast<size_t>(u)].locked;
            queue.push_back(v);
        }
    }

    // Every transition out of every state, resolved through the failure
    // chain once here instead of on each decode step. The deepest match wins.
    edges_.assign(nodes_.size(), {});
    for (size_t s = 0; s < nodes_.size(); ++s) {
        const Node &        from = nodes_[s];
        std::vector<Edge> & out  = edges_[s];
        for (int f = static_cast<int>(s);; f = nodes_[static_cast<size_t>(f)].fail) {
            for (const auto & [token, target] : nodes_[static_cast<size_t>(f)].children) {
                const auto at = std::lower_bound(out.begin(), out.end(), token, by_token);
                if (at != out.end() && at->token == token) {
                    continue;
                }
                // Extending the match keeps everything earned so far. Falling
                // back gives back the unfinished part and keeps completed
                // terms; the suffix that still matches is earned again.
                const bool  extends = f == static_cast<int>(s);
                const float delta =
                    nodes_[static_cast<size_t>(target)].earned - from.earned + (extends ? 0.0f : from.locked);
                out.insert(at, Edge{ token, target, delta });
            }
            if (f == root) {
                break;
            }
        }
    }
}

int PhraseBoost::next(int state, int32_t token) const {
    const auto & out = edges_[static_cast<size_t>(state)];
    const auto   at  = std::lower_bound(out.begin(), out.end(), token, by_token);
    return (at != out.end() && at->token == token) ? at->target : root;
}

float PhraseBoost::delta(int state, int32_t token) const {
    const auto & out = edges_[static_cast<size_t>(state)];
    const auto   at  = std::lower_bound(out.begin(), out.end(), token, by_token);
    if (at != out.end() && at->token == token) {
        return at->delta;
    }
    const Node & from = nodes_[static_cast<size_t>(state)];
    return from.locked - from.earned;
}

void PhraseBoost::apply(int state, float * logits, int n, int32_t blank) const {
    const Node & from = nodes_[static_cast<size_t>(state)];
    const float  base = from.locked - from.earned;
    if (base != 0.0f) {
        for (int t = 0; t < n; ++t) {
            if (t != blank) {
                logits[t] += base;
            }
        }
    }
    for (const Edge & e : edges_[static_cast<size_t>(state)]) {
        if (e.token >= 0 && e.token < n && e.token != blank) {
            logits[e.token] += e.delta - base;
        }
    }
}

namespace {

constexpr float kNegInf = -std::numeric_limits<float>::infinity();

float log_add(float a, float b) {
    if (a == kNegInf) {
        return b;
    }
    if (b == kNegInf) {
        return a;
    }
    const float m = std::max(a, b);
    return m + std::log1p(std::exp(-std::fabs(a - b)));
}

// Candidate tokens per frame: the most likely few, and any token that
// extends a hypothesis's match, within this many nats of the frame's best.
constexpr int   kTopTokens = 8;
constexpr float kMaxBehind = 12.0f;

}  // namespace

float CtcBeam::Hyp::total() const {
    return log_add(pb, pnb) + bonus;
}

CtcBeam::CtcBeam(const PhraseBoost & boost, int32_t blank, int beam) :
    boost_(boost),
    blank_(blank),
    beam_(std::max(1, beam)) {
    Hyp start;
    start.pb  = 0.0f;
    start.pnb = kNegInf;
    hyps_.push_back(start);
}

int CtcBeam::child(int parent, const Emission & e) {
    const uint64_t key =
        (static_cast<uint64_t>(static_cast<uint32_t>(parent + 1)) << 32) | static_cast<uint32_t>(e.token);
    const auto it = children_.find(key);
    if (it != children_.end()) {
        return it->second;
    }
    nodes_.push_back(Node{ e, parent });
    const int id = static_cast<int>(nodes_.size()) - 1;
    children_.emplace(key, id);
    return id;
}

void CtcBeam::step(const float * lp, int n, int frame) {
    const auto by_lp = [&](int32_t a, int32_t b) {
        return lp[a] > lp[b];
    };
    top_.clear();
    for (int32_t t = 0; t < n; ++t) {
        if (t == blank_) {
            continue;
        }
        if (static_cast<int>(top_.size()) < kTopTokens) {
            top_.push_back(t);
            std::push_heap(top_.begin(), top_.end(), by_lp);
        } else if (lp[t] > lp[top_.front()]) {
            std::pop_heap(top_.begin(), top_.end(), by_lp);
            top_.back() = t;
            std::push_heap(top_.begin(), top_.end(), by_lp);
        }
    }
    const float lp_blank = blank_ >= 0 && blank_ < n ? lp[blank_] : kNegInf;
    float       best     = lp_blank;
    for (const int32_t t : top_) {
        best = std::max(best, lp[t]);
    }
    const float floor_lp = best - kMaxBehind;

    // A partial match survives silence but not other speech: on a frame
    // where the model hears a token (blank under half), a hypothesis that
    // takes blank there instead of the term's next piece gives back what the
    // match had not locked. Otherwise a hypothesis could hold a bonus it will
    // never earn by staying silent, and the beam, comparing one frame at a
    // time, would keep it over the model's own words.
    const bool speech = lp_blank < -0.6931472f;

    // Next hypotheses keyed by prefix node and automaton state.
    std::vector<Hyp> next;
    next.reserve(hyps_.size() * (kTopTokens + 4));
    auto find_or_add = [&](int node, float bonus, int state) -> Hyp & {
        for (Hyp & h : next) {
            if (h.node == node && h.state == state) {
                return h;
            }
        }
        Hyp h;
        h.node  = node;
        h.pb    = kNegInf;
        h.pnb   = kNegInf;
        h.bonus = bonus;
        h.state = state;
        next.push_back(h);
        return next.back();
    };

    for (size_t i = 0; i < hyps_.size(); ++i) {
        const Hyp     h    = hyps_[i];
        const float   both = log_add(h.pb, h.pnb);
        const int32_t last = h.node >= 0 ? nodes_[static_cast<size_t>(h.node)].emission.token : -1;
        {
            const float give_back = boost_.finish(h.state);
            if (speech && give_back < 0.0f) {
                Hyp & quiet = find_or_add(h.node, h.bonus + give_back, PhraseBoost::root);
                quiet.pb    = log_add(quiet.pb, both + lp_blank);
            } else {
                Hyp & same = find_or_add(h.node, h.bonus, h.state);
                same.pb    = log_add(same.pb, both + lp_blank);
            }
            if (last >= 0) {
                Hyp & same = find_or_add(h.node, h.bonus, h.state);
                same.pnb   = log_add(same.pnb, h.pnb + lp[last]);
            }
        }
        cands_.assign(top_.begin(), top_.end());
        for (const PhraseBoost::Edge & e : boost_.edges(h.state)) {
            if (e.token >= 0 && e.token < n && e.token != blank_) {
                cands_.push_back(e.token);
            }
        }
        std::sort(cands_.begin(), cands_.end());
        cands_.erase(std::unique(cands_.begin(), cands_.end()), cands_.end());
        for (const int32_t c : cands_) {
            if (lp[c] < floor_lp) {
                continue;
            }
            const float p = (c == last ? h.pb : both) + lp[c];
            if (p == kNegInf) {
                continue;
            }
            const int node = child(h.node, Emission{ c, frame, lp[c] });
            Hyp &     ext  = find_or_add(node, h.bonus + boost_.delta(h.state, c), boost_.next(h.state, c));
            ext.pnb        = log_add(ext.pnb, p);
        }
    }

    // Keep the best `beam` by boosted score and, so that a term that falls
    // apart can always fall back to the model's own reading, the best `beam`
    // counting only completed terms.
    const auto settled = [&](const Hyp & h) {
        return h.total() + boost_.finish(h.state);
    };
    std::vector<size_t> order(next.size());
    for (size_t i = 0; i < order.size(); ++i) {
        order[i] = i;
    }
    std::vector<uint8_t> kept(next.size(), 0);
    const size_t         keep = std::min(next.size(), static_cast<size_t>(beam_));
    std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(keep), order.end(),
                      [&](size_t a, size_t b) { return next[a].total() > next[b].total(); });
    for (size_t i = 0; i < keep; ++i) {
        kept[order[i]] = 1;
    }
    std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(keep), order.end(),
                      [&](size_t a, size_t b) { return settled(next[a]) > settled(next[b]); });
    for (size_t i = 0; i < keep; ++i) {
        kept[order[i]] = 1;
    }
    hyps_.clear();
    for (size_t i = 0; i < next.size(); ++i) {
        if (kept[i] != 0) {
            hyps_.push_back(next[i]);
        }
    }
}

void CtcBeam::finish() {
    const Hyp * best       = nullptr;
    float       best_score = kNegInf;
    for (const Hyp & h : hyps_) {
        const float s = h.total() + boost_.finish(h.state);
        if (best == nullptr || s > best_score) {
            best       = &h;
            best_score = s;
        }
    }
    done_.clear();
    for (int node = best != nullptr ? best->node : -1; node >= 0; node = nodes_[static_cast<size_t>(node)].parent) {
        done_.push_back(nodes_[static_cast<size_t>(node)].emission);
    }
    std::reverse(done_.begin(), done_.end());
}

std::vector<CtcBeam::Emission> ctc_beam_decode(const float *       log_probs,
                                               int                 T,
                                               int                 n,
                                               int32_t             blank,
                                               const PhraseBoost & boost,
                                               int                 beam) {
    CtcBeam decoder(boost, blank, beam);
    for (int t = 0; t < T; ++t) {
        decoder.step(log_probs + static_cast<size_t>(t) * static_cast<size_t>(n), n, t);
    }
    decoder.finish();
    return decoder.emissions();
}

}  // namespace transcribe
