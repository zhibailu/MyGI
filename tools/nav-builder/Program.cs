using System.Diagnostics;
using System.Text.Json;
using DotRecast.Core;
using DotRecast.Core.Numerics;
using DotRecast.Recast;
using DotRecast.Recast.Geom;
using DotRecast.Detour;
using DotRecast.Detour.Io;

// Binary geometry is already transformed into Unity world XYZ by the Python owner.
// This process owns Recast build and Detour queries, never keyboard/game state.
static class Program
{
    static readonly JsonSerializerOptions Json = new() { IncludeFields = true };
    static float[] Array(RcVec3f v) => [v.X, v.Y, v.Z];
    static RcVec3f Vec(float[] v) => new(v[0], v[1], v[2]);
    static void Emit(object value) => Console.WriteLine(JsonSerializer.Serialize(value, Json));
    sealed record Profile(float cellSize, float cellHeight, float height, float radius,
                          float maxClimb, float maxSlope);
    sealed record Exclusion(float[][] bounds, string kind, string source);
    sealed record BuildRequest(string geometry, string output, float[][] bounds, Profile profile,
                               Exclusion[]? exclusions = null);
    sealed record RouteRequest(float[] start, float[] end, float horizontalTolerance = 1f,
                               float verticalTolerance = 1f);
    sealed record FollowRequest(float[] previous, float[] observedXZ, float maxDistance = 4f,
                                float maxResidual = .75f);
    sealed record PredictRequest(float[] start,float heading,float seconds,float horizontalSpeed);

    static object Topology(DtNavMesh nav)
    {
        var polygons = new List<object>();
        for (int ti=0; ti<nav.GetMaxTiles(); ti++) {
            var tile = nav.GetTile(ti);
            if (tile?.data?.header == null) continue;
            long basis = nav.GetPolyRefBase(tile);
            for (int pi=0; pi<tile.data.header.polyCount; pi++) {
                var poly = tile.data.polys[pi];
                var vertices = Enumerable.Range(0,poly.vertCount)
                    .Select(i => Array(tile.data.verts.ToVec3(poly.verts[i]*3))).ToArray();
                var neighbours = new List<long>();
                var linkedEdges = new HashSet<int>();
                for (int li=poly.firstLink; li!=DtDetour.DT_NULL_LINK; li=tile.links[li].next) {
                    var link=tile.links[li];
                    if (link.refs==0) continue;
                    neighbours.Add(link.refs); linkedEdges.Add(link.edge);
                }
                polygons.Add(new { reference=basis | (long)pi, vertices, neighbours,
                    boundaries=Enumerable.Range(0,poly.vertCount).Where(i=>!linkedEdges.Contains(i)).ToArray() });
            }
        }
        return new { polygons };
    }

    static void Build(string file)
    {
        var req = JsonSerializer.Deserialize<BuildRequest>(File.ReadAllText(file), Json)!;
        var watch = Stopwatch.StartNew();
        using var reader = new BinaryReader(File.OpenRead(req.geometry));
        if (reader.ReadInt32() != 0x314e4947) throw new InvalidDataException("Geometry magic");
        int nv = reader.ReadInt32(), nf = reader.ReadInt32();
        if (nv <= 0 || nf <= 0 || nv > 20000000 || nf > 20000000) throw new InvalidDataException("Geometry size");
        var vertices = new float[nv * 3];
        var faces = new int[nf * 3];
        for (int i = 0; i < vertices.Length; i++) vertices[i] = reader.ReadSingle();
        for (int i = 0; i < faces.Length; i++) faces[i] = reader.ReadInt32();
        if (reader.BaseStream.Position != reader.BaseStream.Length || faces.Any(v => v < 0 || v >= nv) ||
            vertices.Any(v => !float.IsFinite(v))) throw new InvalidDataException("Geometry payload");
        var p = req.profile;
        var geom = new RcSampleInputGeomProvider(vertices, faces);
        foreach (var exclusion in req.exclusions ?? []) {
            var b = exclusion.bounds;
            if (b.Length != 2 || b.Any(v => v.Length != 3 || v.Any(x => !float.IsFinite(x))) ||
                Enumerable.Range(0,3).Any(i => b[1][i] <= b[0][i]))
                throw new InvalidDataException("Invalid exclusion bounds");
            // Area marking follows Recast radius erosion. Expand the semantic
            // footprint explicitly to preserve the same body clearance at water.
            float x0=b[0][0]-p.radius, z0=b[0][2]-p.radius;
            float x1=b[1][0]+p.radius, z1=b[1][2]+p.radius;
            geom.AddConvexVolume(new RcConvexVolume {
                verts=[x0,0,z0,x1,0,z0,x1,0,z1,x0,0,z1],
                hmin=b[0][1], hmax=b[1][1], areaMod=new RcAreaModification(0)
            });
        }
        RcBuilderResult Bake(RcPartition partition)
        {
            var cfg = new RcConfig(partition, p.cellSize, p.cellHeight,
                p.maxSlope, p.height, p.radius, p.maxClimb, 2, 8, 12, 0.8f, 6, 3, 1,
                true, true, true, new RcAreaModification(1), true);
            return new RcBuilder().Build(geom,
                new RcBuilderConfig(cfg, Vec(req.bounds[0]), Vec(req.bounds[1])), false);
        }
        RcBuilderResult built;
        string partitionUsed = "watershed", contourRetryReason = "";
        try { built = Bake(RcPartition.WATERSHED); }
        catch (Exception error) when (error.Message.StartsWith("rcBuildContours:")) {
            // Watershed can create a region with a hole but no outer outline.
            // Monotone partition avoids holes without dropping source geometry
            // or changing voxel precision, body clearance or water semantics.
            contourRetryReason = error.Message;
            built = Bake(RcPartition.MONOTONE);
            partitionUsed = "monotone";
        }
        var mesh = built.Mesh;
        for (int i = 0; i < mesh.npolys; i++) mesh.flags[i] = 1;
        if (mesh.npolys == 0) {
            Directory.CreateDirectory(req.output);
            File.WriteAllText(Path.Combine(req.output, "polygons.json"), "[]");
            Emit(new { polygons = 0, vertices = mesh.nverts, inputTriangles = nf,
                       buildSeconds = watch.Elapsed.TotalSeconds, profile = p, partition = partitionUsed, contourRetryReason });
            return;
        }
        var detail = built.MeshDetail;
        var data = DtNavMeshBuilder.CreateNavMeshData(new DtNavMeshCreateParams {
            verts = mesh.verts, vertCount = mesh.nverts, polys = mesh.polys,
            polyAreas = mesh.areas, polyFlags = mesh.flags, polyCount = mesh.npolys, nvp = mesh.nvp,
            detailMeshes = detail.meshes, detailVerts = detail.verts, detailVertsCount = detail.nverts,
            detailTris = detail.tris, detailTriCount = detail.ntris,
            walkableHeight = p.height, walkableRadius = p.radius, walkableClimb = p.maxClimb,
            bmin = mesh.bmin, bmax = mesh.bmax, cs = p.cellSize, ch = p.cellHeight, buildBvTree = true
        });
        if (data == null) throw new InvalidDataException("Detour mesh creation failed");
        var nav = new DtNavMesh();
        if (nav.Init(data, 6, 0).Failed()) throw new InvalidDataException("Detour init failed");
        Directory.CreateDirectory(req.output);
        using (var writer = new BinaryWriter(File.Create(Path.Combine(req.output, "navmesh.bin"))))
            new DtMeshSetWriter().Write(writer, nav, RcByteOrder.LITTLE_ENDIAN, false);
        var polygons = new List<float[][]>();
        foreach (var poly in data.polys) {
            var pts = new float[poly.vertCount][];
            for (int j = 0; j < pts.Length; j++) {
                int index = poly.verts[j] * 3;
                pts[j] = [data.verts[index], data.verts[index + 1], data.verts[index + 2]];
            }
            polygons.Add(pts);
        }
        File.WriteAllText(Path.Combine(req.output, "polygons.json"), JsonSerializer.Serialize(polygons, Json));
        Emit(new { polygons = mesh.npolys, vertices = mesh.nverts, inputTriangles = nf,
                   buildSeconds = watch.Elapsed.TotalSeconds, profile = p, partition = partitionUsed, contourRetryReason });
    }

    static RcVec3f RayStart(DtNavMeshQuery query, long reference, RcVec3f point)
    {
        // ClosestPointOnPoly can round an exact boundary outward by one float
        // ULP at world coordinates ~2000. Detour's segment test has no spatial
        // epsilon. Condition boundary starts within the SAME convex polygon;
        // never search another floor or relax collision clearance.
        var nav = query.GetAttachedNavMesh();
        nav.GetTileAndPolyByRefUnsafe(reference, out var tile, out var poly);
        var centre = new RcVec3f();
        float nearest = float.MaxValue;
        for (int i=0; i<poly.vertCount; i++) {
            var a = tile.data.verts.ToVec3(poly.verts[i]*3);
            var b = tile.data.verts.ToVec3(poly.verts[(i+1)%poly.vertCount]*3);
            centre += a;
            float dx=b.X-a.X, dz=b.Z-a.Z;
            float t=Math.Clamp(((point.X-a.X)*dx+(point.Z-a.Z)*dz)/(dx*dx+dz*dz),0,1);
            nearest=MathF.Min(nearest,MathF.Sqrt(MathF.Pow(point.X-a.X-t*dx,2)+MathF.Pow(point.Z-a.Z-t*dz,2)));
        }
        if (nearest > .002f) return point;
        centre *= 1f/poly.vertCount;
        float distance=MathF.Sqrt(MathF.Pow(centre.X-point.X,2)+MathF.Pow(centre.Z-point.Z,2));
        var conditioned=RcVec3f.Lerp(point,centre,MathF.Min(1,.01f/MathF.Max(.01f,distance)));
        if (query.ClosestPointOnPoly(reference,conditioned,out var supported,out _).Failed())
            throw new InvalidOperationException("Boundary-start conditioning failed");
        return supported;
    }

    static object Route(DtNavMeshQuery query, RouteRequest req)
    {
        if (req.start.Length != 3 || req.end.Length != 3 ||
            req.start.Concat(req.end).Any(v => !float.IsFinite(v)) ||
            !float.IsFinite(req.horizontalTolerance) || !float.IsFinite(req.verticalTolerance) ||
            req.horizontalTolerance <= 0 || req.verticalTolerance <= 0)
            throw new ArgumentException("Finite XYZ and positive snap tolerances required");
        var watch = Stopwatch.StartNew();
        var filter = new DtQueryDefaultFilter();
        var ext = new RcVec3f(req.horizontalTolerance, req.verticalTolerance, req.horizontalTolerance);
        query.FindNearestPoly(Vec(req.start), ext, filter, out long sr, out var start, out _);
        query.FindNearestPoly(Vec(req.end), ext, filter, out long er, out var end, out _);
        // Nearest polygon search bounds alone are insufficient to enforce vertical snapping.
        bool Accept(float[] requested, RcVec3f found, long reference) => reference != 0 &&
            MathF.Abs(requested[1] - found.Y) <= req.verticalTolerance &&
            MathF.Sqrt(MathF.Pow(requested[0] - found.X, 2) + MathF.Pow(requested[2] - found.Z, 2)) <= req.horizontalTolerance;
        if (!Accept(req.start, start, sr) || !Accept(req.end, end, er))
            return new { status = "endpoint_not_on_surface", points = System.Array.Empty<float[]>(), queryMs = watch.Elapsed.TotalMilliseconds };
        var corridor = new long[8192];
        var status = query.FindPath(sr, er, start, end, filter, corridor, out int count, corridor.Length);
        bool complete = status.Succeeded() && !status.IsPartial() && count > 0 && corridor[count - 1] == er;
        if (!complete)
            return new { status = "no_complete_walk_path", points = System.Array.Empty<float[]>(), queryMs = watch.Elapsed.TotalMilliseconds };
        var straight = new DtStraightPath[8192];
        var straightStatus = query.FindStraightPath(start, end, corridor, count, straight, out int nstraight,
            straight.Length, DtStraightPathOptions.DT_STRAIGHTPATH_ALL_CROSSINGS);
        if (straightStatus.Failed() || straightStatus.Has(DtStatus.DT_BUFFER_TOO_SMALL))
            throw new InvalidOperationException("Incomplete straight path output");
        var points = straight.Take(nstraight).Select(p => Array(p.pos)).ToArray();
        var cornerStatus = query.FindStraightPath(start, end, corridor, count, straight, out int ncorner,
            straight.Length, 0);
        if (cornerStatus.Failed() || cornerStatus.Has(DtStatus.DT_BUFFER_TOO_SMALL))
            throw new InvalidOperationException("Incomplete corner output");
        var corners = straight.Take(ncorner).Select(p => Array(p.pos)).ToArray();
        double length = 0;
        for (int i = 1; i < points.Length; i++) length += RcVec3f.Distance(Vec(points[i - 1]), Vec(points[i]));
        var rayPath = new long[8192];
        var rayStatus = query.Raycast(sr, RayStart(query,sr,start), end, filter, out float t, out var normal,
            rayPath, out int rayCount, rayPath.Length);
        // A target exactly on a portal can belong to either adjacent polygon.
        // Compare its detail-surface projection on the reached polygon instead
        // of requiring one arbitrary nearest-poly reference to be identical.
        bool direct = false;
        // Detour can return 0.9999999 at a funnel corner on a boundary.
        // Apply the same 2cm endpoint tolerance to the ray's remaining span.
        float remainingRay = MathF.Max(0, 1 - t) * MathF.Sqrt(
            MathF.Pow(end.X-start.X,2)+MathF.Pow(end.Z-start.Z,2));
        if (rayStatus.Succeeded() && !rayStatus.Has(DtStatus.DT_BUFFER_TOO_SMALL) && remainingRay <= .02f && rayCount > 0 &&
            query.ClosestPointOnPoly(rayPath[rayCount - 1], end, out var rayEnd, out _).Succeeded())
            direct = MathF.Abs(rayEnd.Y - end.Y) <= .3f &&
                     MathF.Sqrt(MathF.Pow(rayEnd.X-end.X,2)+MathF.Pow(rayEnd.Z-end.Z,2)) <= .02f;
        return new { status = "complete", points, corners, snappedStart = Array(start), snappedEnd = Array(end),
            length, corridorPolygons = count, directWalk = direct,
            boundaryFraction = t < 1 ? (float?)t : null,
            boundaryNormal = t < 1 ? Array(normal) : null, queryMs = watch.Elapsed.TotalMilliseconds };
    }

    static object Follow(DtNavMeshQuery query, FollowRequest req)
    {
        if (req.previous.Length != 3 || req.observedXZ.Length != 2 ||
            req.previous.Concat(req.observedXZ).Any(v => !float.IsFinite(v)) ||
            !float.IsFinite(req.maxDistance) || !float.IsFinite(req.maxResidual) ||
            req.maxDistance <= 0 || req.maxResidual <= 0) throw new ArgumentException("Invalid grounded observation");
        var previous = Vec(req.previous);
        var target = new RcVec3f(req.observedXZ[0], previous.Y, req.observedXZ[1]);
        if (RcVec3f.Distance(previous, target) > req.maxDistance)
            return new { status = "requires_relocalization", xyz = (float[])null };
        var filter = new DtQueryDefaultFilter();
        query.FindNearestPoly(previous, new RcVec3f(.75f,.6f,.75f), filter,
            out long sr, out var start, out _);
        if (sr == 0 || MathF.Abs(start.Y - previous.Y) > .6f)
            return new { status = "previous_surface_unknown", xyz = (float[])null };
        var visited = new long[256];
        var status = query.MoveAlongSurface(sr, start, target, filter, out var reached,
            visited, out int count, visited.Length);
        float residual = MathF.Sqrt(MathF.Pow(reached.X - target.X, 2) + MathF.Pow(reached.Z - target.Z, 2));
        if (status.Failed() || status.Has(DtStatus.DT_BUFFER_TOO_SMALL) || count == 0 || residual > req.maxResidual)
            return new { status = "observation_inconsistent_with_ground", xyz = (float[])null,
                reason = "surface_motion", xzResidual = residual };
        // Corridor corners are often exactly on an edge. Project onto the reached
        // polygon's detail surface; GetPolyHeight requires strictly inside XZ.
        if (query.ClosestPointOnPoly(visited[count - 1], reached, out var supported, out _).Failed())
            return new { status = "observation_inconsistent_with_ground", xyz = (float[])null,
                reason = "surface_projection", xzResidual = residual };
        residual = MathF.Sqrt(MathF.Pow(supported.X - target.X, 2) + MathF.Pow(supported.Z - target.Z, 2));
        if (residual > req.maxResidual)
            return new { status = "observation_inconsistent_with_ground", xyz = (float[])null,
                reason = "projection_residual", xzResidual = residual };
        return new { status = "ground_surface_estimate", xyz = Array(supported), xzResidual = residual };
    }

    static object Predict(DtNavMeshQuery query,PredictRequest req)
    {
        if(req.start.Length!=3 || req.start.Any(v=>!float.IsFinite(v)) ||
           !float.IsFinite(req.heading) || !float.IsFinite(req.seconds) ||
           !float.IsFinite(req.horizontalSpeed) || req.seconds<=0 || req.seconds>3 ||
           req.horizontalSpeed<=0 || req.horizontalSpeed>30)
            throw new ArgumentException("Finite grounded pose, horizon <= 3s and speed <= 30 required");
        var filter=new DtQueryDefaultFilter();
        query.FindNearestPoly(Vec(req.start),new RcVec3f(.25f,.6f,.25f),filter,
                              out long sr,out var start,out _);
        if(sr==0 || MathF.Abs(start.Y-req.start[1])>.6f ||
           MathF.Sqrt(MathF.Pow(start.X-req.start[0],2)+MathF.Pow(start.Z-req.start[2],2))>.25f)
            return new {status="start_surface_unknown",end=(float[])null};
        start=RayStart(query,sr,start);
        float distance=req.horizontalSpeed*req.seconds;
        float angle=req.heading*MathF.PI/180;
        var desired=new RcVec3f(start.X+MathF.Cos(angle)*distance,start.Y,
                               start.Z-MathF.Sin(angle)*distance);
        var path=new long[8192];
        var status=query.Raycast(sr,start,desired,filter,out float fraction,out var normal,
                                 path,out int count,path.Length);
        if(status.Failed() || status.Has(DtStatus.DT_BUFFER_TOO_SMALL) || count==0)
            return new {status="incomplete_surface_trace",end=(float[])null};
        bool blocked=fraction<1;
        float reachedFraction=Math.Clamp(fraction,0,1);
        // Stop inside the boundary: no wall sliding or switch to another floor.
        float safeFraction=blocked ? MathF.Max(0,reachedFraction-.01f/distance):1;
        var reached=RcVec3f.Lerp(start,desired,safeFraction);
        if(query.ClosestPointOnPoly(path[count-1],reached,out var supported,out _).Failed())
            return new {status="surface_projection_failed",end=(float[])null};
        return new {status=blocked?"blocked_by_model":"ground_motion_estimate",
            start=Array(start),end=Array(supported),requestedDistance=distance,
            reachableFraction=reachedFraction,boundaryNormal=blocked?Array(normal):null,
            seconds=req.seconds,horizontalSpeed=req.horizontalSpeed};
    }

    static void Serve(string file)
    {
        using var reader = new BinaryReader(File.OpenRead(file));
        var nav = new DtMeshSetReader().Read(reader);
        var query = new DtNavMeshQuery(nav);
        Emit(new { ready = true });
        string line;
        while ((line = Console.ReadLine()) != null) {
            try {
                using var request = JsonDocument.Parse(line);
                string op = request.RootElement.TryGetProperty("op", out var value) ? value.GetString() : "route";
                if (op == "route") Emit(Route(query, JsonSerializer.Deserialize<RouteRequest>(line, Json)!));
                else if (op == "routes") Emit(new { routes = request.RootElement.GetProperty("routes")
                    .EnumerateArray().Select(r => Route(query, r.Deserialize<RouteRequest>(Json)!)).ToArray() });
                else if (op == "topology") Emit(Topology(nav));
                else if (op == "follow") Emit(Follow(query, JsonSerializer.Deserialize<FollowRequest>(line, Json)!));
                else if (op == "predict") Emit(Predict(query, JsonSerializer.Deserialize<PredictRequest>(line, Json)!));
                else throw new ArgumentException("Unknown query operation");
            }
            catch (Exception e) { Emit(new { error = e.Message }); }
        }
    }

    static int Main(string[] args)
    {
        try {
            if (args.Length != 2) throw new ArgumentException("build <request.json> | serve <navmesh.bin>");
            if (args[0] == "build") Build(args[1]);
            else if (args[0] == "serve") Serve(args[1]);
            else throw new ArgumentException("Unknown command");
            return 0;
        } catch (Exception e) { Console.Error.WriteLine(e); return 1; }
    }
}
