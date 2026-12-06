struct BVHNode {
    float3 bbox_min;
    float3 bbox_max;

    // which BVH node we should skip
    // to if this node is totally not
    // intersecting the ray
    // if next_index < 0, then we don't
    // have the next node to skip to
    int next_index;

    uint triangle_begin;
    uint triangle_end;

    bool is_leaf;
};

float point_aabb_distance(float3 x, float3 bmin, float3 bmax) {
    return length(x - clamp(x, bmin, bmax));
}

struct ClosestPoint {
    float3 position;
    float3 bary;
};

// From https://iquilezles.org/articles/distfunctions/
ClosestPoint closest_point_triangle(
        float3 p, float3 a, float3 b, float3 c) {
    float3 ba = b - a, pa = p - a;
    float3 cb = c - b, pb = p - b;
    float3 ac = a - c, pc = p - c;
    float3 nor = cross(ba, ac);

    float t0 = clamp(dot(ba, pa) / dot(ba, ba), 0.0, 1.0);
    float t1 = clamp(dot(cb, pb) / dot(cb, cb), 0.0, 1.0);
    float t2 = clamp(dot(ac, pc) / dot(ac, ac), 0.0, 1.0);

    float3 q0 = a + ba * t0;
    float3 q1 = b + cb * t1;
    float3 q2 = c + ac * t2;

    if (sign(dot(cross(ba, nor), pa)) +
        sign(dot(cross(cb, nor), pb)) +
        sign(dot(cross(ac, nor), pc)) < 2.0) {

        float d0 = dot(p - q0, p - q0);
        float d1 = dot(p - q1, p - q1);
        float d2 = dot(p - q2, p - q2);

        if (d0 < d1 && d0 < d2)
            return {q0, float3(1.0 - t0, t0, 0.0)};
        if (d1 < d2)
            return {q1, float3(0.0, 1.0 - t1, t1)};
        return {q2, float3(t2, 0.0, 1.0 - t2)};
    }

    float inv_nor2 = 1.0 / dot(nor, nor);
    float3 q = p - nor * (dot(nor, pa) * inv_nor2);

    float wb = dot(cross(pa, ac), nor) * inv_nor2;
    float wc = dot(cross(pa, ba), nor) * inv_nor2;
    return {q, float3(1.0 - wb - wc, wb, wc)};
}


[shader("compute")]
[numthreads(64, 1, 1)]
void detect_collision(uint tid : SV_DispatchThreadID,
                      StructuredBuffer<float3> positions,
                      StructuredBuffer<float> inv_masses,
                      StructuredBuffer<float4> planes,
                      StructuredBuffer<float4> spheres,
                      StructuredBuffer<float3> mesh_vertices,
                      StructuredBuffer<float3> mesh_vertex_normals,
                      StructuredBuffer<uint3> mesh_triangles,
                      StructuredBuffer<BVHNode> bvh_nodes,
                      RWStructuredBuffer<float4> contact_planes,
                      uniform uint num_particles,
                      uniform uint num_planes,
                      uniform uint num_spheres,
                      uniform uint num_bvh_nodes,
                      uniform float collision_distance,
                      uniform float contact_margin) {
    if (tid >= num_particles) {
        return;
    }
    // TODO: HW 4.6. Your code below.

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


    float meshMinDist = contact_margin + collision_distance;
    int bestTri = -1;
    ClosestPoint bestClosePoint = { float3(0), float3(0) };
    int idBVH = 0;
    while (idBVH < int(num_bvh_nodes)) {
        BVHNode curNode = bvh_nodes[idBVH];
            float dist = point_aabb_distance(curPos, curNode.bbox_min, curNode.bbox_max);
            if (dist >= meshMinDist) {
                idBVH = curNode.next_index;
            } else if (curNode.is_leaf){
                for (uint i = curNode.triangle_begin; i < curNode.triangle_end; i++) {
                    uint3 curTriangle = mesh_triangles[i];
                    float3 a = mesh_vertices[curTriangle[0]];
                    float3 b = mesh_vertices[curTriangle[1]];
                    float3 c = mesh_vertices[curTriangle[2]];
                    ClosestPoint closestPoint = closest_point_triangle(curPos, a, b, c);
                    float distTri = length(curPos - closestPoint.position);
                    if (distTri < meshMinDist) {
                        meshMinDist = distTri;
                        bestTri = int(i);
                        bestClosePoint = closestPoint;
                    }
                }
                idBVH = curNode.next_index;
            }
            else {
                idBVH = idBVH + 1;
            }
    }


    if (bestTri >= 0 && meshMinDist < contact_margin + collision_distance) {
        uint3 newMesh = mesh_triangles[bestTri];
        float3 a = mesh_vertices[newMesh[0]];
        float3 b = mesh_vertices[newMesh[1]];
        float3 c = mesh_vertices[newMesh[2]];
        float3 aNorm = mesh_vertex_normals[newMesh[0]];
        float3 bNorm = mesh_vertex_normals[newMesh[1]];
        float3 cNorm = mesh_vertex_normals[newMesh[2]];
        float3 ng = normalize(cross(b - a, c - a));
        float3 ns = normalize(bestClosePoint.bary[0] * aNorm + bestClosePoint.bary[1] * bNorm + bestClosePoint.bary[2] * cNorm);
        if (dot(ng, ns) < 0.0) {
            ng = -ng;
        }
        float d = dot(ng, bestClosePoint.position);
        float signDist = dot(ng, curPos) - d;
        if (signDist < minDist) {
            minDist = signDist;
            bestPlane = float4(ng, d);
        }
    }

    if (minDist < contact_margin + collision_distance) {
        bestPlane.w += collision_distance;
        contact_planes[tid] = bestPlane;
    } else {
        contact_planes[tid] = float4(0, 0, 0, 0);
    }
}
