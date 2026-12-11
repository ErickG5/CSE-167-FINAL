[shader("compute")]
[numthreads(64, 1, 1)]

void project_constraints(uint tid : SV_DispatchThreadID,
                         StructuredBuffer<float3> positions_in,
                         RWStructuredBuffer<float3> positions_out,
                         StructuredBuffer<float> inv_masses,
                         uniform int2 grid_size,
                         uniform float2 spacing,
                         uniform uint num_particles) {

    if(tid >= num_particles){
        return;
    }

    //determines which flag particles belong to
    int particles_per_flag = grid_size.x * grid_size.y;
    int local_id = int(tid) % particles_per_flag;
    int offset = int(tid) - local_id;

    float2 vertex = float2(local_id % grid_size.x,
                           local_id / grid_size.x);

    int p = int(tid);

    if(inv_masses[p] != 0){

        float3 n1 = 0;
        float3 n2 = 0;
        float3 w1 = 0;
        float3 w2 = 0;
        float3 e1 = 0;
        float3 e2 = 0;
        float3 s1 = 0;
        float3 s2 = 0;
        float3 d1 = 0;
        float3 d2 = 0;
        float3 d3 = 0;
        float3 d4 = 0;

        // Neighbor indices within the current flag
        int n1V = offset + int(((vertex.y-1) * grid_size.x) + vertex.x);
        int n2V = offset + int(((vertex.y-2) * grid_size.x) + vertex.x);
        int w1V = offset + int((vertex.y * grid_size.x) + (vertex.x-1));
        int w2V = offset + int((vertex.y * grid_size.x) + (vertex.x-2));
        int e1V = offset + int((vertex.y * grid_size.x) + (vertex.x+1));
        int e2V = offset + int((vertex.y * grid_size.x) + (vertex.x+2));
        int s1V = offset + int(((vertex.y+1) * grid_size.x) + vertex.x);
        int s2V = offset + int(((vertex.y+2) * grid_size.x) + vertex.x);
        int d1V = offset + int(((vertex.y-1) * grid_size.x) + (vertex.x-1));
        int d2V = offset + int(((vertex.y-1) * grid_size.x) + (vertex.x+1));
        int d3V = offset + int(((vertex.y+1) * grid_size.x) + (vertex.x-1));
        int d4V = offset + int(((vertex.y+1) * grid_size.x) + (vertex.x+1));

        int total = 0;
        float centerW = inv_masses[p];

        if(vertex.y > 0){
            float3 d = positions_in[n1V] - positions_in[p];
            n1 = (centerW/(centerW + inv_masses[n1V])) * (length(d) - spacing.y) * (d/length(d));
            total++;
        }

        if(vertex.y > 1){
            float3 d = positions_in[n2V] - positions_in[p];
            n2 = (centerW/(centerW + inv_masses[n2V])) * (length(d) - (2*spacing.y)) * (d/length(d));
            total++;
        }

        if(vertex.y < grid_size.y-1){
            float3 d = positions_in[s1V] - positions_in[p];
            s1 = (centerW/(centerW + inv_masses[s1V])) * (length(d) - spacing.y) * (d/length(d));
            total++;
        }

        if(vertex.y < grid_size.y-2){
            float3 d = positions_in[s2V] - positions_in[p];
            s2 = (centerW/(centerW + inv_masses[s2V])) * (length(d) - (2*spacing.y)) * (d/length(d));
            total++;
        }

        if(vertex.x > 0){
            float3 d = positions_in[w1V] - positions_in[p];
            w1 = (centerW/(centerW + inv_masses[w1V])) * (length(d) - spacing.x) * (d/length(d));
            total++;
        }

        if(vertex.x > 1){
            float3 d = positions_in[w2V] - positions_in[p];
            w2 = (centerW/(centerW + inv_masses[w2V])) * (length(d) - (2*spacing.x)) * (d/length(d));
            total++;
        }

        if(vertex.x < grid_size.x-1){
            float3 d = positions_in[e1V] - positions_in[p];
            e1 = (centerW/(centerW + inv_masses[e1V])) * (length(d) - spacing.x) * (d/length(d));
            total++;
        }

        if(vertex.x < grid_size.x-2){
            float3 d = positions_in[e2V] - positions_in[p];
            e2 = (centerW/(centerW + inv_masses[e2V])) * (length(d) - (2*spacing.x)) * (d/length(d));
            total++;
        }

        if(vertex.y > 0 && vertex.x > 0){
            float3 d = positions_in[d1V] - positions_in[p];
            d1 = (centerW/(centerW + inv_masses[d1V])) * (length(d) - length(spacing)) * (d/length(d));
            total++;
        }

        if(vertex.y > 0 && vertex.x < grid_size.x-1){
            float3 d = positions_in[d2V] - positions_in[p];
            d2 = (centerW/(centerW + inv_masses[d2V])) * (length(d) - length(spacing)) * (d/length(d));
            total++;
        }

        if(vertex.y < grid_size.y-1 && vertex.x > 0){
            float3 d = positions_in[d3V] - positions_in[p];
            d3 = (centerW/(centerW + inv_masses[d3V])) * (length(d) - length(spacing)) * (d/length(d));
            total++;
        }

        if(vertex.y < grid_size.y-1 && vertex.x < grid_size.x-1){
            float3 d = positions_in[d4V] - positions_in[p];
            d4 = (centerW/(centerW + inv_masses[d4V])) * (length(d) - length(spacing)) * (d/length(d));
            total++;
        }

        positions_out[p] = positions_in[p] +
            ((n1+n2+s1+s2+w1+w2+e1+e2+d1+d2+d3+d4)/total);

    }else{
        positions_out[p] = positions_in[p];
    }
}