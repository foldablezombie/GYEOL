#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <iostream>
int main() {
  @autoreleasepool {
    auto m = MTLCreateSystemDefaultDevice();
    std::cout << m.name.UTF8String << " unified=" << m.hasUnifiedMemory
              << " counter_sets=" << m.counterSets.count << std::endl;
    for (id<MTLCounterSet> s in m.counterSets) {
      std::cout << s.name.UTF8String << std::endl;
      for (id<MTLCounter> c in s.counters)
        std::cout << "  " << c.name.UTF8String << std::endl;
    }
  }
}
