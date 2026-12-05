// Narrow-phase intersection of the tray box / ball with the shipped G1 visual meshes.
// Each mesh owns a static local-space BVH. Queries stop at the first intersecting face.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <vector>

struct Vec {
    double x, y, z;
    double axis(int k) const { return k == 0 ? x : k == 1 ? y : z; }
};
Vec operator+(Vec a, Vec b) { return {a.x+b.x,a.y+b.y,a.z+b.z}; }
Vec operator-(Vec a, Vec b) { return {a.x-b.x,a.y-b.y,a.z-b.z}; }
Vec operator*(Vec a, double b) { return {a.x*b,a.y*b,a.z*b}; }
double dot(Vec a, Vec b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
Vec cross(Vec a, Vec b) { return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x}; }
Vec load_vec(const float *p) { return {p[0],p[1],p[2]}; }
struct Pose {
    Vec p, q;
    double w;
    explicit Pose(const float *v) : p(load_vec(v)), q(load_vec(v+3)), w(v[6]) {}
    Vec rotate(Vec v) const { Vec t=cross(q,v)*2; return v+t*w+cross(q,t); }
    Vec unrotate(Vec v) const { Vec t=cross(q,v)*2; return v-t*w+cross(q,t); }
};

struct Bounds {
    Vec lo{1e30,1e30,1e30}, hi{-1e30,-1e30,-1e30};
    void extend(Vec v) {
        lo={std::min(lo.x,v.x),std::min(lo.y,v.y),std::min(lo.z,v.z)};
        hi={std::max(hi.x,v.x),std::max(hi.y,v.y),std::max(hi.z,v.z)};
    }
    bool overlaps(const Bounds &b) const {
        return lo.x<=b.hi.x && hi.x>=b.lo.x && lo.y<=b.hi.y && hi.y>=b.lo.y && lo.z<=b.hi.z && hi.z>=b.lo.z;
    }
};
using Triangle=std::array<Vec,3>;
struct Face { Triangle vertices; Vec center; };
struct Node { Bounds bounds; int first, end, left=-1, right=-1; };
struct Mesh {
    std::vector<Face> faces;
    std::vector<Node> nodes;
    int build(int first,int end) {
        Node node;
        node.first=first; node.end=end;
        for(int i=first;i<end;i++) for(Vec p:faces[i].vertices) node.bounds.extend(p);
        int index=nodes.size();
        nodes.push_back(node);
        if(end-first>8) {
            Vec span=node.bounds.hi-node.bounds.lo;
            int axis=span.x>=span.y && span.x>=span.z ? 0 : span.y>=span.z ? 1 : 2;
            int mid=(first+end)/2;
            std::nth_element(faces.begin()+first,faces.begin()+mid,faces.begin()+end,
                             [axis](const Face &a,const Face &b){return a.center.axis(axis)<b.center.axis(axis);});
            int left=build(first,mid), right=build(mid,end);
            nodes[index].left=left; nodes[index].right=right;
        }
        return index;
    }
    explicit Mesh(const char *path) {
        std::ifstream in(path,std::ios::binary);
        in.seekg(80);
        uint32_t count=0;
        in.read(reinterpret_cast<char*>(&count),4);
        if(!in || count==0 || count>10000000) throw std::runtime_error("Invalid STL header");
        faces.reserve(count);
        for(uint32_t i=0;i<count;i++) {
            float values[12]; uint16_t attr;
            in.read(reinterpret_cast<char*>(values),48);
            in.read(reinterpret_cast<char*>(&attr),2);
            if(!in) throw std::runtime_error("Truncated STL face");
            Triangle tri{load_vec(values+3),load_vec(values+6),load_vec(values+9)};
            faces.push_back({tri,(tri[0]+tri[1]+tri[2])*(1./3)});
        }
        build(0,count);
    }
    template<class Test> bool touches(const Bounds &bounds,const Test &test) const {
        return touches_if([&](const Bounds &b){ return b.overlaps(bounds); },test);
    }
    template<class Broad,class Test> bool touches_if(const Broad &overlaps,const Test &test,int id=0) const {
        const auto &n=nodes[id];
        if(!overlaps(n.bounds)) return false;
        if(n.left>=0) return touches_if(overlaps,test,n.left) || touches_if(overlaps,test,n.right);
        for(int i=n.first;i<n.end;i++) if(test(faces[i].vertices)) return true;
        return false;
    }
};

bool separated(const Triangle &t,Vec axis,Vec half) {
    double a=dot(t[0],axis),b=dot(t[1],axis),c=dot(t[2],axis);
    double r=std::abs(axis.x)*half.x+std::abs(axis.y)*half.y+std::abs(axis.z)*half.z+1e-12;
    return std::min({a,b,c})>r || std::max({a,b,c})< -r;
}
bool triangle_box(const Triangle &tri,Vec half) {
    const Vec basis[]={{1,0,0},{0,1,0},{0,0,1}};
    for(Vec axis:basis) if(separated(tri,axis,half)) return false;
    if(separated(tri,cross(tri[1]-tri[0],tri[2]-tri[0]),half)) return false;
    for(int i=0;i<3;i++) for(Vec axis:basis)
        if(separated(tri,cross(tri[(i+1)%3]-tri[i],axis),half)) return false;
    return true;
}
bool torso_contact(const Mesh &mesh,const Pose &tray,const Pose &torso,Vec half) {
    Vec center=torso.unrotate(tray.p-torso.p);
    Vec x=torso.unrotate(tray.rotate({1,0,0}));
    Vec y=torso.unrotate(tray.rotate({0,1,0}));
    Vec z=torso.unrotate(tray.rotate({0,0,1}));
    Vec extent{std::abs(x.x)*half.x+std::abs(y.x)*half.y+std::abs(z.x)*half.z,
               std::abs(x.y)*half.x+std::abs(y.y)*half.y+std::abs(z.y)*half.z,
               std::abs(x.z)*half.x+std::abs(y.z)*half.y+std::abs(z.z)*half.z};
    // A thin tilted tray has a large axis-aligned envelope in the hand frame.
    // Test the node bounds along the three tray axes before visiting individual faces.
    const Bounds envelope{center-extent,center+extent};
    auto overlaps = [&](const Bounds &b){
        if (!b.overlaps(envelope)) return false;
        Vec delta=(b.lo+b.hi)*.5-center, e=(b.hi-b.lo)*.5;
        auto reaches = [&](Vec axis,double width){
            return std::abs(dot(delta,axis)) <= width + std::abs(axis.x)*e.x
                    + std::abs(axis.y)*e.y + std::abs(axis.z)*e.z + 1e-10;
        };
        return reaches(z,half.z) && reaches(y,half.y) && reaches(x,half.x);
    };
    return mesh.touches_if(overlaps,[&](const Triangle &source){
        Triangle local;
        for(int i=0;i<3;i++) {
            Vec d=source[i]-center;
            local[i]={dot(d,x),dot(d,y),dot(d,z)};
        }
        return triangle_box(local,half);
    });
}
bool triangle_sphere(const Triangle &tri,Vec center,double r2) {
    Vec normal=cross(tri[1]-tri[0],tri[2]-tri[0]);
    double length2=dot(normal,normal);
    double height=dot(normal,center-tri[0]);
    if(height*height>r2*length2) return false;
    bool inside=length2>1e-24;
    for(int i=0;i<3;i++) {
        Vec edge=tri[(i+1)%3]-tri[i],relative=center-tri[i];
        double t=std::clamp(dot(edge,relative)/std::max(dot(edge,edge),1e-24),0.,1.);
        Vec d=relative-edge*t;
        if(dot(d,d)<=r2) return true;
        inside=inside && dot(cross(edge,relative),normal)>=0;
    }
    return inside;
}
struct Scene {
    Mesh torso,left,right;
    Scene(const char *t,const char *l,const char *r):torso(t),left(l),right(r){}
};
extern "C" void *create_scene(const char *t,const char *l,const char *r) {
    try { return new Scene(t,l,r); } catch(...) { return nullptr; }
}
extern "C" void free_scene(void *scene) { delete static_cast<Scene*>(scene); }
extern "C" void query_scene(void *raw,const float *rows,int n,double hx,double hy,double hz,
                            double radius,uint8_t *out) {
    const Scene &scene=*static_cast<Scene*>(raw);
    #pragma omp parallel for num_threads(4) if(n>=1024)
    for(int i=0;i<n;i++) {
        const float *p=rows+31*i;
        out[3*i]=torso_contact(scene.torso,Pose(p),Pose(p+7),{hx,hy,hz});
        for(int side=0;side<2;side++) {
            Pose hand(p+14+7*side);
            Vec ball=hand.unrotate(load_vec(p+28)-hand.p), e{radius,radius,radius};
            const Mesh &mesh=side==0 ? scene.left : scene.right;
            out[3*i+1+side]=mesh.touches(Bounds{ball-e,ball+e},[&](const Triangle &t){
                return triangle_sphere(t,ball,radius*radius);
            });
        }
    }
}

// Hand poses are supplied in the same order as the per-link visual meshes.
using HandMeshes = std::vector<Mesh>;
extern "C" void *create_hands(const char **paths, int count) {
    try {
        HandMeshes meshes;
        meshes.reserve(count);
        for (int i = 0; i < count; ++i) meshes.emplace_back(paths[i]);
        return new HandMeshes(std::move(meshes));
    } catch (...) { return nullptr; }
}
extern "C" void free_hands(void *raw) { delete static_cast<HandMeshes*>(raw); }

extern "C" void query_hands(void *raw, const float *frames, int n, double hx, double hy,
                            double hz, double radius, uint8_t *out) {
    const auto &meshes = *static_cast<const HandMeshes*>(raw);
    const int count = static_cast<int>(meshes.size());
    #pragma omp parallel for num_threads(4) if(n>=256)
    for (int i = 0; i < n; ++i) {
        const float *row = frames + i * (10 + 7 * count);
        Pose tray(row);
        Vec ball = load_vec(row + 7 + 7 * count);
        for (int j = 0; j < count; ++j) {
            const Pose hand(row + 7 + 7 * j);
            const auto &mesh = meshes[j];
            const Vec local = hand.unrotate(ball - hand.p);
            Vec size{radius,radius,radius};
            auto *hit = out + 2 * (i * count + j);
            hit[0] = torso_contact(mesh, tray, hand, {hx, hy, hz});
            hit[1] = radius > 0 && mesh.touches(Bounds{local-size,local+size}, [&](const Triangle &tri) {
                return triangle_sphere(tri,local,radius*radius);
            });
        }
    }
}
