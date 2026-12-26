#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
struct QItem {
  U from, to;
  float w;
};
struct PairHit {
  U doc, score;
};
static id<MTLComputePipelineState> pipeline;
static id<MTLCommandQueue> queueAA;
static id<MTLDevice> chip;
static ofstream metalLog;
void connectGPU(const char *file, const string &root) {
  chip = MTLCreateSystemDefaultDevice();
  assert(chip);
  NSError *e = nil;
  auto src = [NSString stringWithContentsOfFile:@(file)
                                       encoding:NSUTF8StringEncoding
                                          error:&e];
  auto lib = [chip newLibraryWithSource:src options:nil error:&e];
  if (!lib) {
    NSLog(@"%@", e);
    abort();
  }
  pipeline = [chip newComputePipelineStateWithFunction:
                       [lib newFunctionWithName:@"rankQueries"]
                                                 error:&e];
  assert(pipeline && pipeline.threadExecutionWidth == 32);
  queueAA = [chip newCommandQueue];
  metalLog.open(root + "/gpu.csv");
  metalLog << "model,prep_ms,device_ms,wall_ms,replay_ms,replays,posting_B,"
              "query_B,out_B,scratch_B,errors"
           << endl;
}
template <class X> id<MTLBuffer> upload(const vector<X> &v) {
  if (v.empty())
    return [chip newBufferWithLength:16 options:MTLResourceStorageModeShared];
  return [chip newBufferWithBytes:v.data()
                           length:v.size() * sizeof(X)
                          options:MTLResourceStorageModeShared];
}
template <class Replay>
void rankGPU(string name, unordered_map<U, Bucket> &idx,
             const vector<vector<Item>> &docs, const vector<double> &norm,
             const vector<int> &top, Replay replay) {
  @autoreleasepool {
    double begin = now();
    U p = norm.size(), n = docs.size() - p;
    vector<Item> posts;
    vector<QItem> query;
    vector<U> row{0};
    for (auto &[k, b] : idx) {
      b.start = posts.size();
      for (auto t : b.rows)
        posts.push_back({t.id, float(t.value / norm[t.id])});
    }
    for (U i = p; i < docs.size(); i++) {
      double len = 0;
      for (auto f : docs[i]) {
        auto it = idx.find(f.id);
        if (it == idx.end() || it->second.rows.empty())
          continue;
        auto &b = it->second;
        double w = sqrt(f.value) *
                   (p == 256 ? log1p(double(p) / b.df) : log(double(p) / b.df));
        len += w * w;
        query.push_back({b.start, U(b.start + b.rows.size()), float(w)});
      }
      len = sqrt(len);
      for (U j = row.back(); j < query.size(); j++)
        query[j].w /= len;
      row.push_back(query.size());
    }
    auto a = upload(posts), b = upload(query), c = upload(row);
    constexpr U batch = 512;
    auto d = [chip newBufferWithLength:4 * p * min(batch, n)
                               options:MTLResourceStorageModeShared];
    auto e = [chip newBufferWithLength:11 * sizeof(PairHit) * n
                               options:MTLResourceStorageModeShared];
    assert(a && b && c && d && e);
    double t = now(), device = 0;
    for (U l = 0; l < n; l += batch)
      @autoreleasepool {
        auto cmd = [queueAA commandBuffer];
        auto enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pipeline];
        [enc setBuffer:a offset:0 atIndex:0];
        [enc setBuffer:b offset:0 atIndex:1];
        [enc setBuffer:c offset:0 atIndex:2];
        [enc setBuffer:d offset:0 atIndex:3];
        [enc setBuffer:e offset:0 atIndex:4];
        U desc[] = {p, l};
        [enc setBytes:desc length:8 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(min(batch, n - l), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        assert(cmd.status == MTLCommandBufferStatusCompleted);
        device += cmd.GPUEndTime - cmd.GPUStartTime;
      }
    double ready = now();
    vector<int> gpu(n * 10, -1);
    int rechecked = 0;
    for (U i = 0; i < n; i++) {
      auto z = (PairHit *)e.contents + 11 * i;
      bool uncertain = false;
      for (int j = 0; j < 11 && z[j].score; j++) {
        if (j > 0 &&
            z[j - 1].score - z[j].score <= 768 + 2 * (row[i + 1] - row[i]))
          uncertain = true;
        if (j < 10)
          gpu[i * 10 + j] = z[j].doc;
      }
      if (uncertain) {
        replay(p + i, gpu);
        rechecked++;
      }
    }
    double end = now();
    int errors = 0;
    for (size_t k = 0; k < top.size(); k++)
      errors += gpu[k] != top[k];
    metalLog << setprecision(9) << name << "," << 1000 * (t - begin) << ","
             << 1000 * device << "," << 1000 * (end - t) << ","
             << 1000 * (end - ready) << "," << rechecked << "," << a.length
             << "," << b.length + c.length << "," << e.length << "," << d.length
             << "," << errors << endl;
    assert(errors == 0);
  }
}
