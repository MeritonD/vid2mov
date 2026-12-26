// Offscreen triangle pass for MuJoCo's visual scene when OpenGL is unavailable.
// Vertex coordinates are camera-space (right, down, depth) in metres.
#include <algorithm>
#include <cmath>
#include <vector>

struct Vec {
    float x, y, z;
    Vec operator+(Vec a) const { return {x+a.x, y+a.y, z+a.z}; }
    Vec operator-(Vec a) const { return {x-a.x, y-a.y, z-a.z}; }
    Vec operator*(float t) const { return {x*t, y*t, z*t}; }
};
static inline float cross(Vec a, Vec b) { return a.x*b.y - a.y*b.x; }

extern "C" void draw_mesh(int width, int height, float focal, int id,
                          int nv, const Vec* vertices, int nf, const int* faces,
                          const Vec* normals, const int* normal_faces,
                          int* ids, float* depth, Vec* surface) {
    std::vector<Vec> projected(nv);
    for (int j=0; j<nv; j++) {
        Vec v = vertices[j];
        float iz = 1.f/std::max(.001f,v.z);
        projected[j] = {width*.5f+focal*v.x*iz, height*.5f+focal*v.y*iz, iz};
    }
    for (int i=0; i<3*nf; i+=3) {
        Vec a = projected[faces[i]], b = projected[faces[i+1]], c = projected[faces[i+2]];
        Vec u=b-a, v=c-a;
        float area=cross(u,v);
        if (std::abs(area)<1e-7f) continue;
        int x0=std::max(0, (int)std::floor(std::min({a.x,b.x,c.x})));
        int x1=std::min(width-1, (int)std::max({a.x,b.x,c.x}));
        int y0=std::max(0, (int)std::floor(std::min({a.y,b.y,c.y})));
        int y1=std::min(height-1, (int)std::max({a.y,b.y,c.y}));
        for (int y=y0; y<=y1; y++) {
            for (int x=x0; x<=x1; x++) {
                Vec p={x+.5f-a.x,y+.5f-a.y,0};
                float wb=cross(p,v)/area, wc=cross(u,p)/area, wa=1-wb-wc;
                if (std::min({wa,wb,wc}) < -1e-5f) continue;
                wa*=a.z; wb*=b.z; wc*=c.z;
                int k=y*width+x;
                float z=1.f/(wa+wb+wc);
                if (depth[k]<=z) continue;
                depth[k]=z;
                ids[k]=id;
                surface[k]=(normals[normal_faces[i]]*wa + normals[normal_faces[i+1]]*wb
                            + normals[normal_faces[i+2]]*wc)*z;
            }
        }
    }
}
