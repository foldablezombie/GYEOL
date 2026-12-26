#include "engine.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
using Buffer = id<MTLBuffer>;
struct Inputs {
  vector<Pair> spans, query;
  vector<U> entries, row{0};
  L sharedOps = 0, hits = 0;
  Inputs(const Index &a) {
    auto &g = a.g;
    bool kt = a.mode.kt(), group = a.mode.grouped();
    U scale = a.mode.interval() || a.mode.m == 9 ? 255 : 16383;
    auto q = [&](double w, U i) {
      return min(scale, U(floor(w / g.length[i] * scale)));
    };
    spans.resize(g.post.size());
    vector<U> per(g.post.size()), pop(g.post.size());
    for (auto f : layout(g, a.mode.reorder())) {
      vector<U> values;
      // Gate with the unrounded per-feature ordering, even for coarse runs.
      double boundary = -1;
      if (a.mode.gate()) {
        vector<double> ranks;
        for (auto e : g.post[f])
          if (e.i < g.p)
            ranks.push_back(g.weights[e.j] / g.length[e.i]);
        if (ranks.size() > TopCount) {
          nth_element(ranks.begin(), ranks.begin() + TopCount - 1, ranks.end(),
                      greater<double>());
          boundary = ranks[TopCount - 1] * (1 - 1e-10);
        }
      }
      for (auto e : g.post[f])
        if (e.i < g.p) {
          U value = kt ? g.job.counts[e.j] : q(g.weights[e.j], e.i);
          bool weak =
              a.mode.gate() && g.weights[e.j] / g.length[e.i] < boundary;
          values.push_back((value << 16) | (weak ? 32768 : 0) | e.i);
        }
      pop[f] = values.size();
      U start = entries.size();
      if (group) {
        sort(values.begin(), values.end());
        for (U i = 0; i < values.size();) {
          if (i % 32 == 0 || (values[i] >> 16) != (values[i - 1] >> 16))
            per[f]++;
          entries.push_back(values[i++]);
        }
      } else {
        per[f] = pop[f];
        entries.insert(entries.end(), values.begin(), values.end());
      }
      spans[f] = {start, U(entries.size()) - start};
    }
    for (U i = g.p; i < g.n; i++) {
      for (U h = g.ptr[i]; h < g.ptr[i + 1]; h++)
        if (g.job.counts[h]) {
          U f = g.tf[h].i;
          query.push_back({f, kt ? g.job.counts[h] : q(g.weights[h], i)});
          hits += pop[f];
          sharedOps += per[f];
        }
      row.push_back(query.size());
    }
  }
};
struct Replay {
  const Index &a;
  vector<int> out;
  struct Local {
    vector<U> active, marks;
    vector<double> sum;
    vector<Hit<double>> scored;
    U fallback = 0;
    L candidates = 0;
  } w[workers];
  Replay(const Index &a) : a(a), out((a.g.n - a.g.p) * TopCount, -1) {
    for (auto &s : w) {
      s.marks.resize(a.g.p);
      s.sum.resize(a.g.p);
      s.active.reserve(a.g.p);
      s.scored.reserve(a.g.p);
    }
  }
  void run(int thread, U start, U n, const U *data) {
    auto &s = w[thread];
    auto &g = a.g;
    fill(s.marks.begin(), s.marks.end(), 0);
    s.fallback = 0;
    s.candidates = 0;
    for (U i = thread; i < n; i += workers) {
      U r = start + i, doc = g.p + r;
      auto ids = data + 65 * i;
      U k = ids[0], stamp = r + 1;
      s.active.clear();
      s.scored.clear();
      if (k <= 64) {
        for (U j = 1; j <= k; j++) {
          U d = ids[j];
          assert(d < g.p && s.marks[d] != stamp);
          s.marks[d] = stamp;
          s.sum[d] = 0;
          s.active.push_back(d);
        }
      } else
        s.fallback++;
      // Recheck the shortlist in the original feature order. Full-row
      // fallback also covers tables at capacity and ties at the output limit.
      for (U h = g.ptr[doc]; h < g.ptr[doc + 1]; h++) {
        for (auto [d, v] : g.post[g.tf[h].i]) {
          if (d >= g.p)
            break;
          if (s.marks[d] != stamp) {
            if (k <= 64)
              continue;
            s.marks[d] = stamp;
            s.sum[d] = 0;
            s.active.push_back(d);
          }
          if (a.mode.kt())
            s.sum[d] +=
                g.job.lut[g.job.counts[h] * g.job.stride + g.job.counts[v]];
          else
            s.sum[d] += g.weights[h] * g.weights[v];
        }
      }
      for (U d : s.active) {
        double v = a.mode.kt() ? g.job.correct(doc, d, U(s.sum[d]))
                               : s.sum[d] / (g.length[doc] * g.length[d]);
        s.scored.push_back({int(d), v});
      }
      s.candidates += s.active.size();
      U count = min<U>(TopCount, s.scored.size());
      partial_sort(s.scored.begin(), s.scored.begin() + count, s.scored.end());
      for (U j = 0; j < TopCount; j++)
        out[r * TopCount + j] = j < count ? s.scored[j].id : -1;
    }
  }
  void finish(U start, U n, const U *data) {
    thread th[workers];
    for (int i = 0; i < workers; i++)
      th[i] = thread(&Replay::run, this, i, start, n, data);
    for (auto &q : th)
      q.join();
  }
};
int main(int argc, char **argv) {
  @autoreleasepool {
    assert(argc == 5);
    string set = argv[3], dir = string(argv[1]) + "/" + set + "/",
           truth = string(argv[2]) + "/" + set + "/";
    bool real = set == "real";
    U p = real ? 16902 : 256, n = real ? 40000 : 512, N = n - p,
      tail = real ? 256 : 32;
    Graph g(dir, "Y3", n, p);
    auto gpu = MTLCreateSystemDefaultDevice();
    assert(gpu);
    auto queue = [gpu newCommandQueue];
    cerr << gpu.name.UTF8String << endl;
    for (id<MTLCounterSet> s in gpu.counterSets)
      for (id<MTLCounter> counter in s.counters)
        cerr << counter.name.UTF8String << endl;
    auto src = [NSString
        stringWithContentsOfFile:[NSString stringWithUTF8String:argv[4]]
                        encoding:NSUTF8StringEncoding
                           error:nil];
    assert(src);
    NSError *error = nil;
    auto lib = [gpu newLibraryWithSource:src options:nil error:&error];
    if (!lib) {
      cerr << error.localizedDescription.UTF8String;
      return 2;
    }
    auto pipe = [gpu
        newComputePipelineStateWithFunction:[lib
                                                newFunctionWithName:@"retrieve"]
                                      error:&error];
    if (!pipe) {
      cerr << error.localizedDescription.UTF8String;
      return 3;
    }
    assert(pipe.threadExecutionWidth == 32);
    auto alloc = [&](L bytes) {
      auto b = [gpu newBufferWithLength:max<L>(4, bytes)
                                options:MTLResourceStorageModeShared];
      assert(b);
      return b;
    };
    cout << setprecision(10)
         << "model,round,mode,index_B,query_B,output_B,resident_B,prepare_ms,"
            "upload_ms,gpu_ms,submit_ms,replay_ms,total_ms,refined,overflow,"
            "ops_ceiling,errors"
         << endl;
    for (int m = 0; m < 10; m++)
      @autoreleasepool {
        auto ref = loadVector<int>(truth + (m == 1 ? "select10.top" : "Y3.top"),
                                   N * TopCount);
        Index a(Mode{m}, g);
        Replay replay(a);
        double t = now();
        Inputs packed(a);
        vector<Buffer> v;
        L indexB = 0;
        auto push = [&](auto &data, bool store = true) {
          L size = store ? bytes(data) : 4;
          auto b = alloc(size);
          v.push_back(b);
          if (store) {
            memcpy(b.contents, data.data(), size);
            indexB += size;
          }
        };
        push(packed.spans);
        push(packed.entries);
        v.push_back(alloc(bytes(packed.query)));
        v.push_back(alloc(bytes(packed.row)));
        push(g.job.lut, m == 1);
        push(g.job.penalty, m == 1);
        push(g.job.totals, m == 1);
        v.push_back(alloc(16));
        v.push_back(alloc(N * 65 * 4));
        double prep = (now() - t) * 1e3;
        L resident = 0;
        for (auto b : v)
          resident += b.length;
        for (int it = -2; it < 10; it++)
          for (int part = 0; part < (a.mode.delta() ? 2 : 1); part++)
            @autoreleasepool {
              U count = part ? tail : N, start = N - count;
              fill(replay.out.begin() + start * TopCount, replay.out.end(), -1);
              U begin = packed.row[start], end = packed.row[N];
              U params[] = {U(m), p, g.job.stride, start};
              double t0 = now();
              memcpy(v[7].contents, params, 16);
              memcpy(v[2].contents, packed.query.data() + begin,
                     (end - begin) * 8);
              U *dst = (U *)v[3].contents;
              for (U i = 0; i <= count; i++)
                dst[i] = packed.row[start + i] - begin;
              double t1 = now();
              auto cmd = [queue commandBuffer];
              auto enc = [cmd computeCommandEncoder];
              [enc setComputePipelineState:pipe];
              for (U i = 0; i < v.size(); i++)
                [enc setBuffer:v[i] offset:0 atIndex:i];
              [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
              [enc endEncoding];
              [cmd commit];
              [cmd waitUntilCompleted];
              assert(cmd.status == MTLCommandBufferStatusCompleted);
              double t2 = now();
              replay.finish(start, count, (const U *)v.back().contents);
              double t3 = now();
              L errors = 0;
              for (U i = 0; i < N * TopCount; i++)
                errors += ref[i] != replay.out[i];
              U overflow = 0;
              L candidates = 0;
              for (auto &c : replay.w) {
                overflow += c.fallback;
                candidates += c.candidates;
              }
              if (it >= 0 || errors)
                cout << a.mode.name() << "," << it << ","
                     << (part ? "append" : "full") << "," << indexB << ","
                     << (end - begin) * 8 + (count + 1) * 4 + 16 << ","
                     << count * 65 * 4 << "," << resident << "," << prep << ","
                     << (t1 - t0) * 1000 << ","
                     << (cmd.GPUEndTime - cmd.GPUStartTime) * 1e3 << ","
                     << (t2 - t1) * 1e3 << "," << (t3 - t2) * 1e3 << ","
                     << (t3 - t0) * 1e3 << "," << candidates << "," << overflow
                     << "," << (part ? 0 : packed.sharedOps) << "," << errors
                     << endl;
              assert(errors == 0);
              if (it == 0 && !part)
                save(dir + a.mode.name() + ".gpu", replay.out);
            }
        cerr << a.mode.name() << " passed" << endl;
      }
  }
}
