[shader("compute")]
[numthreads(64, 1, 1)]
void detect_collision(uint tid : SV_DispatchThreadID,
                      StructuredBuffer<float3> positions,
                      StructuredBuffer<float> inv_masses,
                      // Plane stores (a, b, c, d) where ax+by+cz=d
                      // a, b, c are normalized to a unit 3D vector
                      StructuredBuffer<float4> planes,
                      // Sphere stores center (xyz) + radius (w)
                      StructuredBuffer<float4> spheres,
                      // Contact plane: dot(n, x) = d, with unit normal n
                      // Set to (0, 0, 0, 0) if there is no contact
                      RWStructuredBuffer<float4> contact_planes,
                      uniform uint num_particles,
                      uniform uint num_planes,
                      uniform uint num_spheres,
                      // How much should we shift the generated 
                      // contact plane in the normal direction
                      // (similar to how we shifted the floor by 0.03
                      //  earlier)
                      uniform float collision_distance,
                      // When the signed distance function
                      // evaluates to a value below 
                      // contact_margin + collision_distance
                      // (even when it's positive), we count the
                      // particle to be inside the collider and
                      // a collision event has happened.
                      uniform float contact_margin) {
    if (tid >= num_particles) {
        return;
    }
    // TODO: HW 4.5. Your code below.
    float minDist = 1e30;
    float4 bestPlane = float4(0, 0, 0, 0);
    float3 curPos = positions[tid];
    for (uint i = 0; i < num_planes; i++) {
        float4 curPlane = planes[i];
        float dist = dot(curPlane.xyz, curPos) - curPlane.w;
        if (dist < minDist) {
            minDist = dist;
            bestPlane = curPlane;
        }
    }
    for (uint i = 0; i < num_spheres; i++) {
        float4 curSphere = spheres[i];
        float3 toP = curPos - curSphere.xyz;
        float lenToP = length(toP);
        if (lenToP < 1e-6) {
            continue;
        }
        float sphereDist = lenToP - curSphere.w;
        if (sphereDist < minDist) {
            minDist = sphereDist;
            float3 n = toP / lenToP;
            float3 surfacePoint = curSphere.xyz + curSphere.w * n;
            float d = dot(n, surfacePoint);
            bestPlane = float4(n, d);
        }
    }
    if (minDist < contact_margin + collision_distance) {
        bestPlane.w += collision_distance;
        contact_planes[tid] = bestPlane;
    } else {
        contact_planes[tid] = float4(0, 0, 0, 0);
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void project_constraints(uint tid : SV_DispatchThreadID,
                         StructuredBuffer<float3> positions_in,
                         StructuredBuffer<float3> old_positions,
                         RWStructuredBuffer<float3> positions_out,
                         StructuredBuffer<float> inv_masses,
                         StructuredBuffer<uint> row_ptr,
                         StructuredBuffer<uint> neighbors,
                         StructuredBuffer<float> neighbor_rest,
                         // Contact plane: dot(n, x) = d, with unit normal n
                         StructuredBuffer<float4> contact_planes,
                         uniform uint num_particles,
                         uniform float static_friction,
                         uniform float kinetic_friction) {
    if (tid >= num_particles) {
        return;
    }
    // TODO: HW 4.5. Your code below.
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
        if (dLen < 1e-6) {
            continue;
        }
        float3 correction = (centerW / (centerW + inv_masses[neighbor])) * (dLen - restLen) * (d / dLen);
        sum += correction;
        count++;
    }
    float3 x = 0;
    if (count > 0) {
        x = positions_in[tid] + sum / count;
    } else {
        x = positions_in[tid];
    }
    // contact goes here
    float4 partContact = contact_planes[tid];
    if (dot(partContact.xyz, partContact.xyz) > 0) {
        float signDist = dot(partContact.xyz, x) - partContact.w;
        float newDist = max(-signDist, 0);
        x += newDist * partContact.xyz;
        float3 tanDisplacement = x - old_positions[tid] - dot(x - old_positions[tid], partContact.xyz) * partContact.xyz;
        float tangentLen = length(tanDisplacement);
        if (tangentLen <= static_friction * newDist) {
            x -= tanDisplacement;
        } else {
            float3 tanDirection = tanDisplacement / tangentLen;
            tanDirection = tanDirection * min(kinetic_friction * newDist, tangentLen);
            x -= tanDirection;
        }
    }
    positions_out[tid] = x;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void update_velocity(uint tid : SV_DispatchThreadID,
                     RWStructuredBuffer<float3> positions,
                     StructuredBuffer<float3> old_positions,
                     RWStructuredBuffer<float3> velocities,
                     StructuredBuffer<float> inv_masses,
                     uniform uint num_particles,
                     uniform float dt) {
    if (tid >= num_particles) {
        return;
    }
    // TODO: HW 4.5. Your code below.
    uint p = tid;

    float3 pOld = old_positions[p];
    float3 pNew = positions[p];


    float3 vNew = (pNew - pOld) / dt;
    positions[p] = pNew;

    velocities[p] = vNew;
}
