//for this we are doing Jacobi iteration over Gauss Seidel iteration because its just easier to do and code, and also it doesn't depend on other values in the same iteration
//this is basically in charge of applying constant forces

[shader("compute")]
[numthreads(64, 1, 1)]
void predict(uint tid : SV_DispatchThreadID,
             RWStructuredBuffer<float3> velocities,
             RWStructuredBuffer<float3> old_velocities,
             RWStructuredBuffer<float3> density,
             RWStructuredBuffer<float3> old_density,
             uniform float3 spacing,
             uniform int3 grid_size,
             uniform uint num_particles,
             // time step size
             uniform float dt) {
    if (tid >= num_particles) {
        return;
    }

    float3 vertex =float3(tid %grid_size.x,(tid/grid_size.x)% grid_size.y, tid/(grid_size.x* grid_size.y));

    //this gives us the x and z(2d in 3d) that allows us to sample it later
    //this is an actual distance thingymajob
    float sX = vertex.x - velocities[tid].x * dt / spacing.x;
    float sY = vertex.y - velocities[tid].y * dt / spacing.y;
    float sZ = vertex.z - velocities[tid].z * dt / spacing.z;

    //makes sure they don't go beyond buffer
    //this also makes it so we aren't calculating anything beyond our grid
    sX = clamp(sX,0,float(grid_size.x -1));
    sY = clamp(sY,0,float(grid_size.y -1));
    sZ = clamp(sZ,0,float(grid_size.z -1));

    //this is for density advection
    //gets the closest grid spaces and their densities
    float3 A = float3(floor(sX),floor(sY),floor(sZ));
    float3 B = float3(ceil(sX),floor(sY),floor(sZ));
    float3 C = float3(floor(sX),ceil(sY),floor(sZ));
    float3 D = float3(ceil(sX),ceil(sY),floor(sZ));
    float3 E = float3(floor(sX),floor(sY),ceil(sZ));
    float3 F = float3(ceil(sX),floor(sY),ceil(sZ));
    float3 G = float3(floor(sX),ceil(sY),ceil(sZ));
    float3 H = float3(ceil(sX),ceil(sY),ceil(sZ));

    int layerSize = grid_size.x * grid_size.y;

    float3 AD = density[A.x + A.y * grid_size.x + A.z * layerSize];
    float3 BD = density[B.x + B.y * grid_size.x + B.z * layerSize];
    float3 CD = density[C.x + C.y * grid_size.x + C.z * layerSize];
    float3 DD = density[D.x + D.y * grid_size.x + D.z * layerSize];
    float3 ED = density[E.x + E.y * grid_size.x + E.z * layerSize];
    float3 FD = density[F.x + F.y * grid_size.x + F.z * layerSize];
    float3 GD = density[G.x + G.y * grid_size.x + G.z * layerSize];
    float3 HD = density[H.x + H.y * grid_size.x + H.z * layerSize];

    

    //gets percentages betweent the variables
    float w = sX - floor(sX);
    float h = sY - floor(sY);
    float f = sZ - floor(sZ);

    //interpolate along x
    float3 row00 = AD * (1-w) + BD * w;
    float3 row10 = CD * (1-w) + DD * w;
    float3 row01 = ED * (1-w) + FD * w;
    float3 row11 = GD * (1-w) + HD * w;

    //interpolate in y
    float3 lowerLayer = row00 * (1-h) + row10 * h;
    float3 upperLayer = row01 * (1-h) + row11 * h;

    //interpolate along z
    float3 down = lowerLayer * (1-f) + upperLayer * f;

    //now doing the same but for velocity advection
    //gets the closest grid spaces and their densities
    float3 velocityA = velocities[int(A.x) + int(A.y)*grid_size.x + int(A.z) * layerSize];
    float3 velocityB = velocities[int(B.x) + int(B.y)*grid_size.x + int(B.z) * layerSize];
    float3 velocityC = velocities[int(C.x) + int(C.y)*grid_size.x + int(C.z) * layerSize];
    float3 velocityD = velocities[int(D.x) + int(D.y)*grid_size.x + int(D.z) * layerSize];
    float3 velocityE = velocities[int(E.x) + int(E.y)*grid_size.x + int(E.z) * layerSize];
    float3 velocityF = velocities[int(F.x) + int(F.y)*grid_size.x + int(F.z) * layerSize];
    float3 velocityG = velocities[int(G.x) + int(G.y)*grid_size.x + int(G.z) * layerSize];
    float3 velocityH = velocities[int(H.x) + int(H.y)*grid_size.x + int(H.z) * layerSize];

    //interpolate along x
    float3 velocityRow00 = velocityA * (1-w) +velocityB * w;
    float3 velocityRow10 = velocityC * (1-w) +velocityD * w;
    float3 velocityRow01 = velocityE * (1-w) +velocityF * w;
    float3 velocityRow11 = velocityG * (1-w) +velocityH * w;

    //interpolate y
    float3 velocityLowerLayer = velocityRow00 * (1-h) +velocityRow10 * h;
    float3 velocityUpperLayer = velocityRow01 * (1-h) +velocityRow11 * h;

    //interpolate z
    float3 downV = velocityLowerLayer * (1-f) + velocityUpperLayer * f;


    //just keeping it like this since we are keeping it flat on a plane with no 3d yet
    old_velocities[tid] = downV;
    old_density[tid] = down;


    
}

//this is in charge of figuring out interactions between grids
[shader("compute")]
[numthreads(64, 1, 1)]
void project_constraints(uint tid : SV_DispatchThreadID,
                         StructuredBuffer<float3> velocities_in,
                         RWStructuredBuffer<float3> velocities_out,
                         StructuredBuffer<float3> density_in,
                         RWStructuredBuffer<float3> density_out,
                         RWStructuredBuffer<float3> old_density,
                         RWStructuredBuffer<float> divergence,
                         StructuredBuffer<float> pressure_in,
                        RWStructuredBuffer<float> pressure_out,
                         uniform float3 spacing,
                         uniform int3 grid_size,
                         uniform uint num_particles) {
    if (tid >= num_particles) {
        return;
    }
    float3 vertex =float3(tid %grid_size.x,(tid/grid_size.x)% grid_size.y, tid/(grid_size.x* grid_size.y));
    //carries the densitys of the 2d grid of around the center current grid piece
    // Density diffusion: check the six neighboring cells
    float3 topD = 0;
    float3 botD = 0;
    float3 leftD = 0;
    float3 rightD =0;
    float3 frontD = 0;
    float3 backD = 0;

    float3 centerDensityOld = old_density[tid];
    float3 diffStep = float3(0.1, 0.1, 0.1);

    int total = 0;
    int layerSize = grid_size.x * grid_size.y;

    //neighbors of x
    if(vertex.x> 0){
        leftD = density_in[tid - 1];
        total++;
    }
    if(vertex.x < grid_size.x - 1){
        rightD = density_in[tid + 1];
        total++;
    }
    //neighbors of y
    if (vertex.y > 0) {
        topD = density_in[tid - grid_size.x];
        total++;
    }
    if (vertex.y <grid_size.y - 1) {
        botD = density_in[tid + grid_size.x];
        total++;
    }
    //neighbors of z
    if(vertex.z > 0){
        frontD = density_in[tid - layerSize];
        total++;
    }
    if(vertex.z < grid_size.z - 1){
        backD = density_in[tid + layerSize];
        total++;
    }

    //calculating the new density
    float3 neighborSum = topD + botD + leftD + rightD + frontD + backD;

    float3 centerDensityNew =(centerDensityOld + diffStep * neighborSum) /(1 + total * diffStep);

    density_out[tid] = centerDensityNew;

    //now we solve for divergence
    //divergence is essentially figuring out if more velocity is going into the cell then leaving it
    //if this is the case it is basically compressing, if not it is expanding
    //since this fluid in incompressible, we need to take into account the pushback basically
    float3 leftV = 0;
    float3 rightV =0;
    float3 topV = 0;
    float3 botV =0;
    float3 frontV =0;
    float3 backV = 0;

    //neighbors of x
    if(vertex.x > 0){
        leftV = velocities_in[tid - 1];
    }
    if(vertex.x < grid_size.x - 1){
        rightV = velocities_in[tid + 1];
    }
    //neighbors of y
    if(vertex.y > 0){
        topV = velocities_in[tid-grid_size.x];
    }
    if(vertex.y < grid_size.y - 1){
        botV = velocities_in[tid+grid_size.x];
    }

    //neighbors of z
    if(vertex.z > 0){
        frontV = velocities_in[tid - layerSize];
    }
    if(vertex.z < grid_size.z - 1){
        backV = velocities_in[tid + layerSize];
    }

    float div =(rightV.x -leftV.x) / (2.0 * spacing.x)+(botV.y - topV.y) / (2.0 * spacing.y) +(backV.z - frontV.z) / (2.0 * spacing.z);

    divergence[tid] = div;

    //now we get the pressure value which tells us how much this is compressing or expanding
    //this kernel is bascially in charge of figuring out the actual pressure values
    float leftP = 0;
    float rightP = 0;
    float topP = 0;
    float botP =0;
    float frontP = 0;
    float backP =0;

    int totalPressure = 0;

    //neighbors of x
    if(vertex.x > 0){
        leftP =pressure_in[tid -1];
        totalPressure++;
    }
    if(vertex.x < grid_size.x - 1){
        rightP =pressure_in[tid +1];
        totalPressure++;
    }

    //neighbors of y
    if(vertex.y > 0){
        topP =pressure_in[tid - grid_size.x];
        totalPressure++;
    }
    if(vertex.y < grid_size.y - 1){
        botP =pressure_in[tid + grid_size.x];
        totalPressure++;
    }

    //neighbors of z
    if(vertex.z > 0){
        frontP =pressure_in[tid - layerSize];
        totalPressure++;
    }
    if(vertex.z < grid_size.z - 1){
        backP =pressure_in[tid +layerSize];
        totalPressure++;
    }

    float h2 = spacing.x * spacing.x;

    float newPressure =(leftP + rightP +topP + botP + frontP + backP- h2 * div) / float(totalPressure);

    pressure_out[tid] = newPressure;

    //now we need to take into account pressure caused by velocity and correct it



}

//in charge of collisions
[shader("compute")]
[numthreads(64, 1, 1)]
void update_velocity(uint tid : SV_DispatchThreadID,
                     RWStructuredBuffer<float3> velocities,
                     StructuredBuffer<float3> old_velocities,
                     RWStructuredBuffer<float3> density,
                     StructuredBuffer<float3> old_density,
                     StructuredBuffer<float> pressure,
                    uniform float3 spacing,
                    uniform int3 grid_size,
                     uniform uint num_particles,
                     // time step size
                     uniform float dt) {
    if (tid >= num_particles) {
        return;
    }
    float3 vertex =float3(tid %grid_size.x,(tid/grid_size.x)% grid_size.y, tid/(grid_size.x* grid_size.y));

    //we are basically trying to figure out in this part how pressure is affecting velocity and updating it to match that
    float centerP = pressure[tid];

    float leftP =centerP;
    float rightP = centerP;
    float topP = centerP;
    float botP = centerP;
    float frontP = centerP;
    float backP = centerP;

int layerSize = grid_size.x * grid_size.y;

    //getting pressure values
    if(vertex.x > 0){
        leftP = pressure[tid -1];
    }
    if(vertex.x < grid_size.x - 1){
        rightP =pressure[tid + 1];
    }
    if(vertex.y> 0){
        topP = pressure[tid- grid_size.x];
    }
    if(vertex.y < grid_size.y- 1){
        botP = pressure[tid +grid_size.x];
    }
    if(vertex.z > 0){
        frontP = pressure[tid - layerSize];
    }
    if(vertex.z < grid_size.z - 1){
        backP = pressure[tid + layerSize];
    }

    //we are solving for the pressure gradient here, and that is basically asking which way is pressure increasing
    //basically we are subtracting the right side pressure by the left side pressure and figuring out which way it leans more
    //then dividing it by basically the distance between it to get a rate
    float gradX =(rightP - leftP)/(2.0 * spacing.x);
    float gradY =(botP -topP)/(2.0 * spacing.y);
    float gradZ =(backP - frontP)/(2.0 * spacing.z);

    float3 v =old_velocities[tid];

    //we do this because fluid should be pushed away from increasing pressure
    v.x -= gradX;
    v.z -= gradZ;
    v.y -= gradY;

    //fluid near walls apparently becomes close to 0 because of friction
    if(vertex.x == 0 || vertex.x == grid_size.x - 1){
        v.x = 0;
    }
    if(vertex.y == 0 || vertex.y == grid_size.y - 1){
        v.y = 0;
    }
    if(vertex.z == 0 || vertex.z == grid_size.z - 1){
        v.z = 0;
    }

    //then we update it
    velocities[tid] = v;
}
