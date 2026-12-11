[shader("compute")]
[numthreads(64, 1, 1)]
void apply_wind(uint tid : SV_DispatchThreadID,
                StructuredBuffer<float3> positions,
                RWStructuredBuffer<float3> velocities,
                StructuredBuffer<float> inv_masses,
                StructuredBuffer<float3> fluid_velocities,
                uniform float3 room_size,
                uniform float3 spacing,
                uniform int3 grid_size,
                uniform uint num_particles,
                uniform float dt) {

    if(tid >= num_particles){
        return;
    }

    //ignore pinned cloth vertices
    if(inv_masses[tid] == 0){
        return;
    }

    float3 p = positions[tid];

    //ignore vertices outside the fluid box
    if(any(abs(p) > room_size * 0.5)){
        return;
    }

    //converting world coordinates to fluid grid coordinates
    float3 grid_position = (p + room_size * 0.5) / spacing - 0.5;

    float sX = clamp(grid_position.x, 0, float(grid_size.x - 1));
    float sY = clamp(grid_position.y, 0, float(grid_size.y - 1));
    float sZ = clamp(grid_position.z, 0, float(grid_size.z - 1));

    //get neighboring fluid cells
    int3 A = int3(floor(sX), floor(sY), floor(sZ));
    int3 B = int3(ceil(sX), floor(sY), floor(sZ));
    int3 C = int3(floor(sX), ceil(sY), floor(sZ));
    int3 D = int3(ceil(sX), ceil(sY), floor(sZ));
    int3 E = int3(floor(sX), floor(sY), ceil(sZ));
    int3 F = int3(ceil(sX), floor(sY), ceil(sZ));
    int3 G = int3(floor(sX), ceil(sY), ceil(sZ));
    int3 H = int3(ceil(sX), ceil(sY), ceil(sZ));

    int layerSize = grid_size.x * grid_size.y;

    //get surrounding fluid velocities
    float3 velocityA = fluid_velocities[A.x + A.y * grid_size.x + A.z * layerSize];
    float3 velocityB = fluid_velocities[B.x + B.y * grid_size.x + B.z * layerSize];
    float3 velocityC = fluid_velocities[C.x + C.y * grid_size.x + C.z * layerSize];
    float3 velocityD = fluid_velocities[D.x + D.y * grid_size.x + D.z * layerSize];
    float3 velocityE = fluid_velocities[E.x + E.y * grid_size.x + E.z * layerSize];
    float3 velocityF = fluid_velocities[F.x + F.y * grid_size.x + F.z * layerSize];
    float3 velocityG = fluid_velocities[G.x + G.y * grid_size.x + G.z * layerSize];
    float3 velocityH = fluid_velocities[H.x + H.y * grid_size.x + H.z * layerSize];

    float w = sX - floor(sX);
    float h = sY - floor(sY);
    float f = sZ - floor(sZ);

    //interpolates along x
    float3 row00 = velocityA * (1-w) + velocityB * w;
    float3 row10 = velocityC * (1-w) + velocityD * w;
    float3 row01 = velocityE * (1-w) + velocityF * w;
    float3 row11 = velocityG * (1-w) + velocityH * w;

    //interpolates along y
    float3 lowerLayer = row00 * (1-h)+ row10 * h;
    float3 upperLayer = row01 * (1-h)+ row11 * h;

    //interpolates along z
    float3 windVelocity = lowerLayer * (1-f) + upperLayer * f;

    //added wind drag to cloth
    float windStrength = 5;
    float3 relativeVelocity = windVelocity - velocities[tid];

    velocities[tid] += relativeVelocity *
                       saturate(windStrength * inv_masses[tid] * dt);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void sustain_wind(
    uint tid : SV_DispatchThreadID,
    RWStructuredBuffer<float3> fluid_velocities,
    StructuredBuffer<float3> target_velocities,
    uniform uint num_particles,
    uniform float dt,
    uniform float time,
    uniform int3 grid_size) {

    if(tid >= num_particles){
        return;
    }

    int index = int(tid);

    float x = float(index % grid_size.x) / float(grid_size.x - 1);
    float y = float((index / grid_size.x) % grid_size.y)/ float(grid_size.y - 1);
    float z = float(index / (grid_size.x * grid_size.y)) / float(grid_size.z - 1);

    float gust = 1.0+ 0.25 * sin(9.0 * z - 1.7 * time)+ 0.15 * sin(13.0 * z - 3.1 * time);

    float3 target = target_velocities[tid] * gust;

    //lateral disturbance
    target.x += 2.8 * sin(14.0 * z - 3.7 * time);
    target.x += 1.1 * sin(23.0 * z - 6.1 * time + 5.0 * y);

    //vertical distrubances
    target.y += 0.8 * sin(11.0 * z - 2.3 * time + 3.0 * x);
    target.y += 0.45 * sin(19.0 * z - 4.9 * time);

    fluid_velocities[tid] +=(target - fluid_velocities[tid])* saturate(8.0 * dt);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void sustain_flag_wind(
    uint tid : SV_DispatchThreadID,
    RWStructuredBuffer<float3> fluid_velocities,
    StructuredBuffer<float3> target_velocities,
    uniform uint num_particles,
    uniform float dt,
    uniform float time,
    uniform int3 grid_size) {

    if(tid >= num_particles){
        return;
    }

    int index = int(tid);

    float x = float(index % grid_size.x) / float(grid_size.x - 1);
    float y = float((index / grid_size.x) % grid_size.y)/ float(grid_size.y - 1);
    float z = float(index / (grid_size.x * grid_size.y)) / float(grid_size.z - 1);

    float gust = 1.0+ 0.25 * sin(9.0 * x - 1.7 * time)+ 0.15 * sin(13.0 * x - 3.1 * time);

    float3 target = target_velocities[tid] * gust;

    //lateral disturbance
    target.z += 1.7 * sin(14.0 * x - 3.7 * time);
    target.z += 0.65 * sin(23.0 * x - 6.1 * time + 5.0 * y);

    //vertical distrubances
    target.y += 0.8 * sin(11.0 * x - 2.3 * time + 3.0 * z);
    target.y += 0.45 * sin(19.0 * x - 4.9 * time);

    fluid_velocities[tid] +=(target - fluid_velocities[tid])* saturate(8.0 * dt);
}