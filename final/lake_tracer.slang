import hw3_common;

static const int SAMPLES_PER_SIDE = 1;
static float3 sunDir = float3(0, 0.08, -1);
static float3 sunColor = float3(1.9, 1.45, 0.0);

float3 groundColor(float3 p) {
    float3 grass = float3(0.1, 0.25, 0.0);
    float3 dirt = float3(0.35, 0.25, 0.2);
    float2 dir1 = normalize(float2(1, 0.3));
    float2 dir2 = normalize(float2(-0.5, 0.9));
    float2 dir3 = normalize(float2(0.2, -0.7));
    float2 dir4 = normalize(float2(-0.8, 0.4));
    float side1 = 0.006 * sin(3.5 * dot(dir1, float2(p.x, p.z)));
    float side2 = 0.003 * sin(4.1 * dot(dir2, float2(p.x, p.z)));
    float side3 = 0.03 * sin(1.3 * dot(dir3, float2(p.x, p.z)));
    float side4 = 0.025 * sin(2.1 * dot(dir4, float2(p.x, p.z)));
    float totalSides = side1 + side2 + side3 + side4;
    float A = 0.064;
    float t = saturate(totalSides / (2 * A) + 0.5);
    float3 blend = lerp(grass, dirt, t);
    return blend;
}

float fakeHeight(float x, float z, float time) {
    float g = 1.2;
    float2 position = float2(x, z);
    float2 warp = position + float2(0.3 * sin(2 * z + 1), 0.3 * sin(0.5 * x + 0.4));
    float2 dir1 = normalize(float2(1, 0.3));
    float2 dir2 = normalize(float2(0.5, 0.9));
    float2 dir3 = normalize(float2(0.2, 0.7));
    float2 dir4 = normalize(float2(-0.8, 0.4));
    float2 dir5 = normalize(float2(0.6, -0.7));
    float2 dir6 = normalize(float2(-0.3, -1.0));

    float dirDot1 = dot(dir1, warp);
    float dirDot2 = dot(dir2, warp);
    float dirDot3 = dot(dir3, warp);
    float dirDot4 = dot(dir4, warp);
    float dirDot5 = dot(dir5, warp);
    float dirDot6 = dot(dir6, warp);

    float wave1 = 0.03 * sin(4 * dirDot1 - (sqrt(g * 4) * time)+1.7);
    float wave2 = 0.009 * sin(11 * dirDot2 - (sqrt(g * 11) * time) + 2.9);
    float wave3 = 0.0025 * sin(17 * dirDot3 - (sqrt(g * 17) * time) + 5.3);
    float wave4 = 0.0003 * sin(23 * dirDot4 - (sqrt(g * 23) * time) + 3.8);
    float wave5 = 0.0002 * sin(29 * dirDot5 - (sqrt(g * 29) * time) + 0.6);
    float wave6 = 0.00015 * sin(37 * dirDot6 - (sqrt(g * 37) * time) + 4.2);

    float totalWave = wave1 + wave2 + wave3 + wave4 + wave5 + wave6;
    float val1 = x / 8;
    float val2 = (z - 1.5) / 5;
    float ellipseVal = val1 * val1 + val2 * val2;
    float factor = saturate((ellipseVal - 0.44) / 1.5);
    float camDist = length(position);
    float fade = pow(saturate(1 - (camDist / 35)), 1.5);
    float envelope = 0.75 + 0.25 * sin(0.4 * dot(dir2, position) + 0.9 + 0.15 * time);

    return totalWave * fade * factor * envelope;
}

float3 lakeNorm(float x, float z, float time) {
    float e = 0.01;
    float hx = (fakeHeight(x + e, z, time) - fakeHeight(x - e,z, time)) / (2 * e);
    float hz = (fakeHeight(x, z + e, time) - fakeHeight(x, z - e, time))/ (2 * e);
    float3 normVect = normalize(float3(-hx, 1, -hz));
    return normVect;
}

float3 sky(float3 direction) {
    float3 norm = normalize(direction);
    float3 normSunDir = normalize(sunDir);
    float cosToSun = dot(norm, normSunDir);
    float disk = 0;
    if (cosToSun > 0.99996192306) {
        disk = 1;
    }
    float glow = pow(max(cosToSun, 0), 64);
    float yComp = norm.y;
    float3 horizonColor = float3(0.9, 0.45, 0.3);
    float3 zenithColor = float3(0.7, 0.0, 0.4);
    float t = saturate(yComp);
    float shape = pow(t, 0.75);
    float3 blend = lerp(horizonColor, zenithColor, shape) + glow * float3(0.9, 0.45, 0.0) + disk * sunColor;
    return blend;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void compute_main(uint2 tid : SV_DispatchThreadID,
                  uniform float3 background,
                  uniform Camera camera,
                  StructuredBuffer<Shape> shapes,
                  uniform int num_shapes,
                  StructuredBuffer<Sphere> spheres,
                  StructuredBuffer<TriangleMesh> meshes,
                  StructuredBuffer<float3> vertices,
                  StructuredBuffer<float3> vertex_normals,
                  StructuredBuffer<uint3> triangles,
                  StructuredBuffer<BVHNode> bvh_nodes,
                  StructuredBuffer<PointLight> lights,
                  StructuredBuffer<float3> cloth_pos,
                  StructuredBuffer<uint3> cloth_tri,
                  uniform uint num_cloth_tri, 
                  uniform int num_lights,
                  uniform int max_depth,
                  RWTexture2D<float4> image,
                  uniform float time) {
    uint width, height;
    image.GetDimensions(width, height);
    if (tid.x >= width || tid.y >= height) {
        return;
    }

    float3 pixelColor = float3(0.0, 0.0, 0.0);

    image[tid] = float4(background, 1.0);
    float aspectRatio = float(width) / float(height);
    for (int sy = 0; sy < SAMPLES_PER_SIDE; sy++) {
        for (int sx = 0; sx < SAMPLES_PER_SIDE; sx++) {
            float pxPlacementX = float(tid.x + ((sx + 0.5)) / float(SAMPLES_PER_SIDE)) / float(width);
            float pxPlacementY = float(tid.y + ((sy + 0.5)) / float(SAMPLES_PER_SIDE)) / float(height);

            //tldr is that basically before we assumed the fov was 90 degrees and now it isn't
            float fovLength = radians(camera.fov_x);
            //so the fov basically determines like how much of the screen we can see from the stationary 1 position
            float focalWidth = 2 * tan(fovLength/2);
            float focalHeight = focalWidth/aspectRatio;

            //since it affects the length of the viewable screen then we need to take it into account when tranlating that percentage into screen space
            float xPlanePos = -focalWidth/2 + (pxPlacementX * focalWidth);
            float yPlanePos = focalHeight/2 + (pxPlacementY * -focalHeight);

            float3 origin = float3(0, 0, 0);
            //both the origin and direction need to be put into world space
            float3 originToWorld = xform_pt(camera.cam_to_world, origin);
            float3 direction = float3(xPlanePos, yPlanePos, -1) - origin;
            //changes the camera to point ray from camera space(camera to screen) to world space, a place where the camera and transformed object coexist
            float3 directionToWorld = xform_vec(camera.cam_to_world, direction);



            float3 color = 0.0;
            float3 throughput = 1.0;
            float3 originToObjectFinal = float3(0, 0, 0);
            float3 directionToObjectFinal = float3(0, 0, 0);
            for (int b = 0; b < max_depth; b++) {
                // compute contribution from point lights    
                float closeT = 1e30;
                int closestIndex = -1;
                //vertex normals of closest triangle just because I'm lazy to find so they are just saved outside scope
                float3 n0;
                float3 n1;
                float3 n2;
                float3 closestBay;
                for (int i = 0; i < num_shapes; i++) {
                    //now this is pretty much to change the ray so it hits the theoretical untransformed object
                    float3 directionToObject = xform_vec(shapes[i].world_to_obj, directionToWorld);
                    float3 originToObject = xform_pt(shapes[i].world_to_obj, originToWorld);
                    //for some reason type is defined as 0 and 1
                    if(shapes[i].type == 0){
                        float3 sphereCenter = spheres[shapes[i].index].center;
                        float sphereRadius = spheres[shapes[i].index].radius;
                        float3 oc = originToObject - sphereCenter;
                        float A = dot(directionToObject, directionToObject);
                        float B = 2 * dot(oc, directionToObject);
                        float C = dot(oc, oc) - (sphereRadius * sphereRadius);
                        float2 t;
                        bool tF = solve_quadratic(A, B, C, t);
                        if (tF == false) {
                            continue;
                        }
                        float tNear = min(t.x, t.y);
                        float tFar = max(t.x, t.y);
                        float tHit;
                        if (tNear > EPSILON) {
                            tHit = tNear;
                        } else if (tFar > EPSILON) {
                            tHit = tFar;
                        } else {
                            continue;
                        }
                        if (tHit < closeT) {
                            closeT = tHit;
                            closestIndex = i;
                            originToObjectFinal = originToObject;
                            directionToObjectFinal = directionToObject;
                        }
                    }else{
                        //should contains the outputted baycentrix coordinates of output
                        float3 bay;
                        //should contain intersection time t
                        float t;
                        int root = meshes[shapes[i].index].bvh_root_index;
                        int current = root;
                        int end = bvh_nodes[current].next_index;
                        //iterates through bvh nodes to find leaf node
                        while(current < end){
                            //checks if this intersects the bounding box
                            bool intersect = intersect_aabb(bvh_nodes[current].bbox_min, bvh_nodes[current].bbox_max, originToObject,directionToObject,EPSILON,closeT);
                            //if it intersects then it adds one to advance to child node in predetermined order
                            if(!intersect){
                                current = bvh_nodes[current].next_index;
                                //so that we just go to the next index
                                continue;
                            }

                            //so the main reason this is inside of the loop is that there is a chance that none of the triangles will intersect so you need to go to the next leaf
                            if(bvh_nodes[current].is_leaf){
                                //you have to loop through all of the triangles of the leaf node
                                for(int j = bvh_nodes[current].triangle_begin; j < bvh_nodes[current].triangle_end; j++ ){
                                    //gets active triangles using offset
                                    //honestly I think this still works with the bvh optimization, but I'm not sure
                                    uint3 tri = triangles[j]+ meshes[shapes[i].index].vertex_offset;
                                    float3 p0 = vertices[tri[0]];
                                    float3 p1 = vertices[tri[1]];
                                    float3 p2 = vertices[tri[2]];
                                    bool hit = intersect_tri(p0,p1,p2,originToObject,directionToObject,EPSILON,closeT,bay,t);
                                    //basically if t is less that means that there is a triangle closer to the camera
                                    if(hit &&  t < closeT){
                                        closeT = t;
                                        closestIndex = i;
                                        originToObjectFinal = originToObject;
                                        directionToObjectFinal = directionToObject;
                                        n0 = vertex_normals[tri[0]];
                                        n1 = vertex_normals[tri[1]];
                                        n2 = vertex_normals[tri[2]];
                                        closestBay = bay;
                                    }
                                }
                            }
            

                            current+=1;
                        }
                        
                    }
                }
                int clothHit = -1;
                float3 barys;
                float tcloth;
                for (uint i = 0; i < num_cloth_tri; i++) {
                    float3 corner1 = cloth_pos[cloth_tri[i].x];
                    float3 corner2 = cloth_pos[cloth_tri[i].y];
                    float3 corner3 = cloth_pos[cloth_tri[i].z];
                    bool intersect = intersect_tri(corner1, corner2, corner3, originToWorld, directionToWorld, EPSILON, closeT, barys, tcloth);
                    if (intersect && tcloth < closeT) {
                        closeT = tcloth;
                        closestIndex = -3;
                        clothHit = int(i);
                    }
                }
                float waterLevel = -1.0;
                float tLake = 0.0;
                if (abs(directionToWorld.y) > 0.00001) {
                    tLake = (waterLevel - originToWorld.y) / directionToWorld.y;
                }
                float3 hitLake = 0.0;
                if (tLake > EPSILON && tLake < closeT) {
                    hitLake = originToWorld + (tLake * directionToWorld);
                    if (-40 < hitLake.x && hitLake.x < 40 && -55 < hitLake.z && hitLake.z < 2) {
                        closeT = tLake;
                        closestIndex = -2;
                    }
                }
                if (closestIndex == -1) {
                    color += sky(directionToWorld) * throughput;
                    break;
                }

                if (closestIndex == -3) {
                    float3 hitPoint = originToWorld + closeT * directionToWorld;
                    float3 corner1 = cloth_pos[cloth_tri[clothHit].x];
                    float3 corner2 = cloth_pos[cloth_tri[clothHit].y];
                    float3 corner3 = cloth_pos[cloth_tri[clothHit].z];
                    float3 clothNorm = normalize(cross(corner2 - corner1, corner3 - corner1));
                    if (dot(clothNorm, directionToWorld) > 0) {
                        clothNorm = -clothNorm;
                    }
                    float3 contribution = float3(0, 0, 0);
                    for (int j = 0; j < num_lights; j++) {
                        float3 toLight = lights[j].position - hitPoint;
                        float3 lightDir = normalize(toLight);
                        float cosine = max(dot(clothNorm, lightDir), 0.0);
                        float sqrDist = dot(toLight, toLight);
                        contribution += float3(0.55, 0.12, 0.1) * lights[j].intensity * cosine / sqrDist;

                    }   
                    color += throughput * contribution;
                    break;
                }

                if (closestIndex == -2) {
                    float3 normLake = lakeNorm(hitLake.x, hitLake.z, time);
                    float3 normDistLake = normalize(directionToWorld);
                    float cosLake = saturate(dot(-normDistLake, normLake));
                    float reflectance = 0.02 + (1 - 0.02) * pow((1 - cosLake), 5);
                    float3 waterColorDeep = float3(0.0, 0.0, 0.14);
                    float3 waterColorShallow = float3(0.0, 0.1, 0.2);
                    color += lerp(waterColorShallow,waterColorDeep,cosLake) * (1 - reflectance) * throughput;
                    throughput *= reflectance;
                    originToWorld = hitLake;
                    float3 normSunDir = normalize(sunDir);
                    float3 reflectedDir = reflect(normalize(directionToWorld), normLake);
                    float closeToSun = pow(max(dot(reflectedDir, normSunDir), 0), 600);
                    color += sunColor * closeToSun * throughput;
                    directionToWorld = reflect(directionToWorld, normLake);
                    continue;
                }



                float3 hitPoint = originToObjectFinal + (closeT * directionToObjectFinal);
                //so once it hits the untransformed object, that hitpoint doesn't tell us where to render it on the screen so we need to change it back
                float3 hitPointTransformed = xform_pt(shapes[closestIndex].obj_to_world, hitPoint);
                //need to take into account normal can be calculates with mesh shape or sphere
                float3 normal;
                float3 normalTransformed;
                if(shapes[closestIndex].type == 0){
                    normal = normalize(hitPoint - spheres[shapes[closestIndex].index].center);
                    //you also need to normalize it again because the transformation can make it longer then 1
                    //world_to_obj is already the inverse of obj_to_world, so we just need to take the transpose of it
                    normalTransformed = normalize(xform_vec(transpose(shapes[closestIndex].world_to_obj), normal));
                }else{
                    normal = normalize(closestBay.x * n0 + closestBay.y * n1 + closestBay.z * n2);
                    normalTransformed = normalize(xform_vec(transpose(shapes[closestIndex].world_to_obj), normal));
                }
                float3 contribution = float3(0, 0, 0);
                for (int j = 0; j < num_lights; j++) {
                    float3 toLight = lights[j].position - hitPointTransformed;
                    float3 lightDir = normalize(toLight);
                    float cosine = max(dot(normalTransformed, lightDir), 0.0);
                    float sqrDist = dot(toLight, toLight);
                    float3 material = float3(0.0, 0.0, 0.0);
                    if (closestIndex == 0) {
                        material = groundColor(hitPointTransformed);
                    } else {
                        material = shapes[closestIndex].Kd;
                    }
                    
                    float3 lightColor = lights[j].intensity;
                    float3 combination = material * lightColor * cosine / sqrDist;
                    bool blocked = false;
                    for (int k = 0; k < num_shapes; k++) {
                        if(j == 1 && shapes[k].type == 1 && shapes[k].index == 1){
                            continue;
                        }
                        if(shapes[k].type == 0){
                            float3 sphereCenter = spheres[shapes[k].index].center;
                            float sphereRadius = spheres[shapes[k].index].radius;
                            //hitPointTransformed is still in world space and for this to work it needs to be in objectSpace
                            float3 oc = xform_pt(shapes[k].world_to_obj, hitPointTransformed) - sphereCenter;
                            //changes the light to be in object space so its compatible
                            float3 toLightObject = xform_vec(shapes[k].world_to_obj, toLight);
                            float A = dot(toLightObject, toLightObject);
                            float B = 2 * dot(oc, toLightObject);
                            float C = dot(oc, oc) - (sphereRadius * sphereRadius);
                            float2 t;
                            bool tF = solve_quadratic(A, B, C, t);
                            if (tF == false) {
                                continue;
                            }
                            float tNear = min(t.x, t.y);
                            float tFar = max(t.x, t.y);
                            float tHit;
                            if (tNear > EPSILON) {
                                tHit = tNear;
                            } else if (tFar > EPSILON) {
                                tHit = tFar;
                            } else {
                                continue;
                            }
                            if (tHit < 1.0) {
                                blocked = true;
                                break;
                            }
                        }else{
                            //should contains the outputted baycentrix coordinates of output
                            float3 bay;
                            //should contain intersection time t
                            float t;
                            int root = meshes[shapes[k].index].bvh_root_index;
                            int current = root;
                            int end = bvh_nodes[current].next_index;

                            float3 oc = xform_pt(shapes[k].world_to_obj, hitPointTransformed);
                            float3 toLightObject = xform_vec(shapes[k].world_to_obj, toLight);

                            //iterates through bvh nodes to find leaf node
                            while(current < end){
                                //checks if this intersects the bounding box
                                bool intersect = intersect_aabb(bvh_nodes[current].bbox_min, bvh_nodes[current].bbox_max, oc,toLightObject,EPSILON,1);
                                //if it intersects then it adds one to advance to child node in predetermined order
                                if(!intersect){
                                    current = bvh_nodes[current].next_index;
                                    //so that we just go to the next index
                                    continue;
                                }
                                if(bvh_nodes[current].is_leaf){
                                    //you have to loop through all of the triangles on the mesh to see which one is on top and therfore should be considered
                                    for(int j = bvh_nodes[current].triangle_begin; j < bvh_nodes[current].triangle_end; j++ ){
                                        //gets active triangles using offset
                                        uint3 tri = triangles[j]+ meshes[shapes[k].index].vertex_offset;
                                        float3 p0 = vertices[tri[0]];
                                        float3 p1 = vertices[tri[1]];
                                        float3 p2 = vertices[tri[2]];
                                        bool hit = intersect_tri(p0,p1,p2,oc,toLightObject,EPSILON,1,bay,t);
                                        //basically if t is less that means that there is a triangle closer to the camera
                                        if(hit && t < 1){
                                            blocked = true;
                                            break;
                                        }
                                    }
                                }
                                if(blocked){
                                    break;
                                }
                                current+=1;
                            }
                            
                        }
                    }
                    if (blocked == false) {
                        contribution = contribution + combination;
                    }
                }
                color += throughput * contribution;
                throughput *= shapes[closestIndex].Kr;
                originToWorld = hitPointTransformed;
                directionToWorld = reflect(directionToWorld, normalTransformed);
            }
            pixelColor += color;
        }
    }

    image[tid] = float4(pixelColor / float(SAMPLES_PER_SIDE * SAMPLES_PER_SIDE), 1.0);
}
