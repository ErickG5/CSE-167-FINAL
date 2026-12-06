[shader("compute")]
[numthreads(64, 1, 1)]
void project_constraints(uint tid : SV_DispatchThreadID,
                         StructuredBuffer<float3> positions_in,
                         RWStructuredBuffer<float3> positions_out,
                         StructuredBuffer<float> inv_masses,
                         // The CSR matrix data structure
                         StructuredBuffer<uint> row_ptr,
                         StructuredBuffer<uint> neighbors,
                         // Rest lengthes of the neighbor edges
                         StructuredBuffer<float> neighbor_rest,
                         uniform uint num_particles) {
    if (tid >= num_particles) {
        return;
    }
    // TODO: HW 4.4. Your code below.

    if (inv_masses[tid] == 0) {
        positions_out[tid] = positions_in[tid];
        return;
    }

    uint start = row_ptr[tid];
    uint end = row_ptr[tid + 1];
    float3 sum = 0;
    float count = 0;
    float centerW = inv_masses[tid];
    for (uint i = start; i < end; i++) {
        uint neighbor = neighbors[i];
        float restLen = neighbor_rest[i];
        float3 d = positions_in[neighbor] - positions_in[tid];
        float dLen = length(d);
        if(dLen < 1e-6){
            continue;
        }
        float3 correction = (centerW / (centerW + inv_masses[neighbor])) * (dLen - restLen) * (d / dLen);
        sum += correction;
        count++;
    }
    if (count > 0) {
        positions_out[tid] = positions_in[tid] + sum / count;
    } else {
        positions_out[tid] = positions_in[tid];
    }
}
