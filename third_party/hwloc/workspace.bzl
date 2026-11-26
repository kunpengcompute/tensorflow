"""loads the hwloc library, used by TF."""

load("//third_party:repo.bzl", "third_party_http_archive")

def repo():
    third_party_http_archive(
        name = "hwloc",
        urls = [
            "https://storage.googleapis.com/mirror.tensorflow.org/download.open-mpi.org/release/hwloc/v2.0/hwloc-2.0.3.tar.gz",
            "https://download.open-mpi.org/release/hwloc/v2.0/hwloc-2.0.3.tar.gz",
        ],
        sha256 = "64def246aaa5b3a6e411ce10932a22e2146c3031b735c8f94739534f06ad071c",
        strip_prefix = "hwloc-2.0.3",
        build_file = "//third_party/hwloc:BUILD.bazel",
        system_build_file = "//third_party/hwloc:BUILD.system",
        # glibc >= 2.32 no longer ships <sys/sysctl.h>; on Linux the sysctl
        # code paths in hwloc are dead (BSD-only), so drop the include.
        patch_cmds = [
            "f=hwloc/topology.c; " +
            "if [ ! -f \"$f\" ]; then echo \"hwloc: $f not found\" >&2; exit 1; fi; " +
            "sed -i.bak 's|#include <sys/sysctl.h>|/* sysctl is BSD-only; header removed from glibc */|' \"$f\"; rc=$?; rm -f \"$f.bak\"; " +
            "if [ $rc -ne 0 ]; then echo \"hwloc: sed failed on $f\" >&2; exit 1; fi; " +
            "if grep -q '#include <sys/sysctl.h>' \"$f\"; then " +
            "echo \"hwloc: <sys/sysctl.h> include still present in $f\" >&2; exit 1; fi",
        ],
    )
