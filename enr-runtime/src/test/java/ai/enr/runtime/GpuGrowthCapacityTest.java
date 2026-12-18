package ai.enr.runtime;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/** Pure capacity policy test for GpuTransformer KV growth (no GPU required). */
class GpuGrowthCapacityTest {

    @Test
    void largePrefillAllocatesHeadroomUpFrontSoNextDecodeDoesNotCopy() {
        int max = 131072;
        int cap = GpuTransformer.growthCapacity(256, 32808, max);
        assertEquals(32808 + 4101, cap); // needed + max(512, needed/8)
        // Next decode token must not trigger a huge old+new KV copy.
        assertTrue(32816 <= cap);
        // Peak allocation is bounded by the new cache (old was tiny at prefill start).
        assertTrue(cap <= 32808 + 32808 / 8 + 1);
    }

    @Test
    void smallDecodeGrowthUsesQuarterHeadroom() {
        assertEquals(512, GpuTransformer.growthCapacity(256, 257, 131072));
        assertEquals(768, GpuTransformer.growthCapacity(512, 513, 131072));
        assertEquals(100, GpuTransformer.growthCapacity(256, 100, 100));
    }
}
