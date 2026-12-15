// Phrase boosting automaton and CTC beam search (pure host, no model). The scores are the whole
// contract: a wrong one either invents terms or never finds them, and the
// decoder has no other check.

#include "transcribe-phrase-boost.h"

#include <cmath>
#include <cstdio>
#include <initializer_list>
#include <utility>
#include <vector>

namespace {

using Phrases = std::vector<std::vector<int32_t>>;

int g_failures = 0;

void expect(const char * what, float got, float expected) {
    if (std::fabs(got - expected) > 1e-6f) {
        std::fprintf(stderr, "FAIL %s: got %.3f, expected %.3f\n", what, got, expected);
        ++g_failures;
    }
}

// Emits `tokens` from the root and returns the summed score.
float walk(const transcribe::PhraseBoost & b, const std::vector<int32_t> & tokens, int * end_state = nullptr) {
    int   state = transcribe::PhraseBoost::root;
    float total = 0.0f;
    for (const int32_t t : tokens) {
        total += b.delta(state, t);
        state = b.next(state, t);
    }
    if (end_state != nullptr) {
        *end_state = state;
    }
    return total;
}

// Runs CtcBeam over frames of log-probs (one row per frame) and returns the
// written tokens.
std::vector<int32_t> beam(const transcribe::PhraseBoost &         b,
                          const std::vector<std::vector<float>> & frames,
                          int32_t                                 blank) {
    transcribe::CtcBeam g(b, blank, transcribe::kCtcBoostBeam);
    for (size_t f = 0; f < frames.size(); ++f) {
        g.step(frames[f].data(), static_cast<int>(frames[f].size()), static_cast<int>(f));
    }
    g.finish();
    std::vector<int32_t> out;
    for (const auto & e : g.emissions()) {
        out.push_back(e.token);
    }
    return out;
}

void expect_tokens(const char * what, const std::vector<int32_t> & got, const std::vector<int32_t> & expected) {
    if (got != expected) {
        std::fprintf(stderr, "FAIL %s: got", what);
        for (const int32_t t : got) {
            std::fprintf(stderr, " %d", t);
        }
        std::fprintf(stderr, ", expected");
        for (const int32_t t : expected) {
            std::fprintf(stderr, " %d", t);
        }
        std::fprintf(stderr, "\n");
        ++g_failures;
    }
}

// A frame over 6 classes (blank = 5): `top` at log-prob 0, `second` `gap`
// nats behind, the rest far behind.
std::vector<float> frame(int top, int second = -1, float gap = 1.0f) {
    std::vector<float> row(6, -20.0f);
    row[static_cast<size_t>(top)] = 0.0f;
    if (second >= 0) {
        row[static_cast<size_t>(second)] = -gap;
    }
    return row;
}

// A frame over 6 classes with the given log-probs; the rest far behind.
std::vector<float> row(std::initializer_list<std::pair<int, float>> probs) {
    std::vector<float> r(6, -20.0f);
    for (const auto & [token, lp] : probs) {
        r[static_cast<size_t>(token)] = lp;
    }
    return r;
}

}  // namespace

int main(void) {
    const Phrases terms = {
        { 1, 2, 3 },
        { 2, 4 },
        {},
        { 1, 2, 3 }
    };
    transcribe::PhraseBoost b;
    b.build(terms, 1.0f);

    // A term's first piece earns nothing; each later matched piece earns the
    // score; an unrelated token earns nothing.
    expect("start a term", b.delta(transcribe::PhraseBoost::root, 1), 0.0f);
    expect("continue a term", b.delta(b.next(transcribe::PhraseBoost::root, 1), 2), 1.0f);
    expect("unrelated from root", b.delta(transcribe::PhraseBoost::root, 9), 0.0f);
    expect("complete term", walk(b, { 1, 2, 3 }), 2.0f);

    // A completed term keeps its bonus whatever follows.
    expect("completed then unrelated", walk(b, { 1, 2, 3, 9, 9 }), 2.0f);

    // A broken match gives back exactly what it had earned.
    expect("broken match", walk(b, { 1, 2, 9 }), 0.0f);
    expect("broken at once", walk(b, { 1, 9 }), 0.0f);

    // Falling back keeps the suffix that still matches another term:
    // 1 2 then 4 completes {2, 4} through the failure link.
    int state = 0;
    expect("suffix completes another term", walk(b, { 1, 2, 4 }, &state), 1.0f);
    expect("and keeps it", walk(b, { 1, 2, 4, 9 }), 1.0f);

    // A term completed only as the tail of a longer unfinished match is not
    // kept when that match breaks: {2, 3} inside {1, 2, 3, 4}.
    const Phrases tail_terms = {
        { 1, 2, 3, 4 },
        { 2, 3 }
    };
    transcribe::PhraseBoost tail;
    tail.build(tail_terms, 1.0f);
    expect("tail term on its own", walk(tail, { 2, 3, 9 }), 1.0f);
    expect("tail term inside a broken match", walk(tail, { 1, 2, 3, 9 }), 0.0f);

    // apply() adds exactly delta() to each non-blank token and leaves blank.
    int s12 = 0;
    walk(b, { 1, 2 }, &s12);
    std::vector<float> logits(6, 0.0f);
    b.apply(s12, logits.data(), static_cast<int>(logits.size()), /*blank=*/5);
    for (int t = 0; t < 5; ++t) {
        expect("apply matches delta", logits[static_cast<size_t>(t)], b.delta(s12, t));
    }
    expect("blank untouched", logits[5], 0.0f);

    // No phrases: empty, and every score is zero.
    transcribe::PhraseBoost none;
    none.build({}, 2.0f);
    if (!none.empty()) {
        std::fprintf(stderr, "FAIL empty automaton reports terms\n");
        ++g_failures;
    }
    expect("empty automaton", none.delta(transcribe::PhraseBoost::root, 1), 0.0f);

    // Depth-scaled scores (NeMo's): the first piece earns alpha, the k-th
    // later piece alpha * (2 + ln(k + 1)); a broken match still gives back
    // everything, and finish() gives back an unfinished one.
    transcribe::PhraseBoost d;
    d.build_depth_scaled(
        {
            { 1, 2, 3 }
    },
        2.0f);
    const float piece1 = 2.0f * (2.0f + std::log(2.0f));
    const float piece2 = 2.0f * (2.0f + std::log(3.0f));
    expect("depth: first piece", d.delta(transcribe::PhraseBoost::root, 1), 2.0f);
    expect("depth: second piece", walk(d, { 1, 2 }) - walk(d, { 1 }), piece1);
    expect("depth: complete term", walk(d, { 1, 2, 3 }), 2.0f + piece1 + piece2);
    expect("depth: broken match", walk(d, { 1, 2, 9 }), 0.0f);
    int d12 = 0;
    walk(d, { 1, 2 }, &d12);
    expect("depth: unfinished gives back", d.finish(d12), -(2.0f + piece1));
    int d123 = 0;
    walk(d, { 1, 2, 3 }, &d123);
    expect("depth: completed keeps", d.finish(d123), 0.0f);

    const int B = 5;  // blank in the beam tests

    // Beam: with terms the audio never has, the standard collapse (drop
    // adjacent duplicates, then blanks), a repeat split by a blank included.
    {
        const std::vector<std::vector<float>> frames = {
            frame(B), frame(1), frame(1), frame(B), frame(1), frame(2), frame(2), frame(B),
        };
        transcribe::PhraseBoost decoy;
        decoy.build_depth_scaled(
            {
                { 3, 3, 3 }
        },
            2.0f);
        expect_tokens("beam: unused terms change nothing", beam(decoy, frames, B), { 1, 1, 2 });
    }

    // Beam: a term whose pieces sit just behind what the model writes (a
    // confident common word, then blanks) wins once its bonus outweighs the
    // gaps; the greedy decoders' flat score, with nothing for the first
    // piece, does not get there.
    {
        const std::vector<std::vector<float>> frames = {
            frame(0, 1, 4.5f),
            frame(B, 2, 1.0f),
            frame(B, 3, 1.0f),
            frame(B),
        };
        transcribe::PhraseBoost flat;
        flat.build(
            {
                { 1, 2, 3 }
        },
            3.0f);
        expect_tokens("beam: flat score keeps the common word", beam(flat, frames, B), { 0 });
        expect_tokens("beam: depth-scaled writes the term", beam(d, frames, B), { 1, 2, 3 });
    }

    // Beam: a term the audio leaves unfinished gives its bonus back, and the
    // model's own reading wins.
    {
        const std::vector<std::vector<float>> frames = {
            frame(0, 1, 0.5f), frame(B), frame(4, 2, 1.0f), frame(B), frame(4, 3, 15.0f), frame(B),
        };
        expect_tokens("beam: half a term reverts", beam(d, frames, B), { 0, 4, 4 });
    }

    // Beam: a term cannot skip the words between its pieces. The model
    // writes 1 2, then the word 4 over several frames, then 3; leaving 4 out
    // would complete the term, but a match that takes blank while the model
    // hears speech gives back its unfinished bonus.
    {
        std::vector<std::vector<float>> frames = { frame(1), frame(B), frame(2), frame(B) };
        for (int f = 0; f < 6; ++f) {
            frames.push_back(row({
                { 4, 0.0f  },
                { B, -1.5f }
            }));
        }
        frames.push_back(frame(B));
        frames.push_back(frame(3));
        frames.push_back(frame(B));
        expect_tokens("beam: words between pieces stay", beam(d, frames, B), { 1, 2, 4, 3 });
    }

    // Beam: unfinished terms cannot crowd the model's own reading out of the
    // beam. The model writes 1 3; boosted hypotheses that follow the term
    // {1 2 3 3} lead the beam for a while and then never finish, so the beam
    // must still hold "1 3" to fall back on.
    {
        transcribe::PhraseBoost t;
        t.build_depth_scaled(
            {
                { 1, 2, 3, 3 }
        },
            2.0f);
        const std::vector<std::vector<float>> frames = {
            row({ { B, 0.0f }, { 1, -2.0f } }
            ),
            row({ { 1, 0.0f } }
            ),
            row({ { B, 0.0f }, { 2, -5.6f }, { 4, -6.2f } }
            ),
            row({ { 3, 0.0f }, { B, -0.6f }, { 4, -6.6f } }
            ),
            row({ { B, 0.0f } }
            ),
            row({ { B, 0.0f }, { 4, -0.9f }, { 1, -1.2f } }
            ),
        };
        expect_tokens("beam: own reading survives", beam(t, frames, B), { 1, 3 });
    }

    if (g_failures == 0) {
        std::printf("phrase_boost_unit: ok\n");
    }
    return g_failures == 0 ? 0 : 1;
}
