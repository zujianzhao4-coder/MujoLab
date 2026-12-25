/*
 * MujoLab -- native launcher for "MujoLab.app".
 *
 * A normal Mach-O bundle executable (not a shell script), so Finder shows the
 * app icon and name, no Terminal window appears, and the app keeps a single
 * Dock entry. It resolves the project directory at run time, redirects output
 * to $HOME/Library/Logs/MujoLab/desktop_app.log (or MUJOLAB_LOG_DIR, avoiding
 * runtime writes under ~/Desktop) and launches the project interpreter via
 * posix_spawn while staying alive in waitpid so macOS tccd preserves this
 * signed Mach-O bundle as the responsible process for ~/Desktop access:
 *
 *     <project>/.venv/bin/python -m app.desktop_app
 *
 * Project lookup order (first hit wins):
 *   1. env MUJOLAB_PROJECT_ROOT (or legacy ROBOTERA_PROJECT_ROOT) -- explicit override
 *   2. $HOME/.config/mujolab/project_root -- saved pointer written by build_app.py --install
 *   3. the bundle's ancestors, up to 4 levels -- bundle still inside the project
 *   4. $HOME/MujoLab or $HOME/mujolab -- standard clone locations
 *
 * On failure every attempt is written to the log and the app exits non-zero
 * instead of failing silently.
 *
 * Before spawning it stops whatever the previous launch left behind: the PID in
 * <log_dir>/desktop_app.pid (plus legacy <project>/logs/desktop_app.pid) gets
 * SIGTERM (then SIGKILL after 1.5 s), so a rebuilt bundle always takes port 8765
 * and shows the new frontend.
 */

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <signal.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;

static volatile sig_atomic_t g_child_pid = 0;

#define APP_NAME "MujoLab"
#define DEFAULT_SUBDIR_PRIMARY "MujoLab"
#define DEFAULT_SUBDIR_LOWER "mujolab"
#define MAX_CANDIDATES 5
/*: How long a previous copy gets to exit after SIGTERM before SIGKILL. */
#define STALE_TERM_TIMEOUT_MS 1500
#define STALE_POLL_INTERVAL_US 50000

static int file_exists(const char *path) {
    struct stat st;
    return stat(path, &st) == 0 && S_ISREG(st.st_mode);
}

static int is_project_root(const char *dir) {
    char probe[PATH_MAX];
    snprintf(probe, sizeof(probe), "%s/run_sim.py", dir);
    return file_exists(probe);
}

/* Directory containing the running executable, without the bundle prefix. */
static void executable_dir(char *out, size_t out_size) {
    char buf[PATH_MAX];
    uint32_t size = sizeof(buf);
    if (_NSGetExecutablePath(buf, &size) != 0) {
        out[0] = '\0';
        return;
    }
    char real[PATH_MAX];
    if (realpath(buf, real) == NULL) {
        snprintf(real, sizeof(real), "%s", buf);
    }
    char *slash = strrchr(real, '/');
    if (slash != NULL) {
        *slash = '\0';
    }
    snprintf(out, out_size, "%s", real);
}

/* Strip "/Contents/MacOS" from the executable directory to get the bundle. */
static void bundle_dir(const char *exe_dir, char *out, size_t out_size) {
    char tmp[PATH_MAX];
    snprintf(tmp, sizeof(tmp), "%s", exe_dir);
    for (int i = 0; i < 2; i++) {
        char *slash = strrchr(tmp, '/');
        if (slash == NULL) {
            out[0] = '\0';
            return;
        }
        *slash = '\0';
    }
    snprintf(out, out_size, "%s", tmp);
}

static int read_saved_project_root(const char *home, char *out, size_t out_size) {
    if (home == NULL || home[0] == '\0') {
        return 0;
    }
    char cfg_path[PATH_MAX];
    int n = snprintf(cfg_path, sizeof(cfg_path), "%s/.config/mujolab/project_root", home);
    if (n <= 0 || (size_t)n >= sizeof(cfg_path)) {
        return 0;
    }
    FILE *fp = fopen(cfg_path, "r");
    if (fp == NULL) {
        return 0;
    }
    char line[PATH_MAX];
    if (fgets(line, sizeof(line), fp) == NULL) {
        fclose(fp);
        return 0;
    }
    fclose(fp);

    char *start = line;
    while (*start != '\0' && isspace((unsigned char)*start)) {
        start++;
    }
    size_t len = strlen(start);
    while (len > 0 && isspace((unsigned char)start[len - 1])) {
        start[--len] = '\0';
    }
    if (start[0] == '\0' || !is_project_root(start)) {
        return 0;
    }
    char resolved[PATH_MAX];
    snprintf(out, out_size, "%s",
             realpath(start, resolved) ? resolved : start);
    return 1;
}

static int find_project_root(char *out, size_t out_size) {
    char exe_dir[PATH_MAX];
    char bundle[PATH_MAX];
    char candidate[PATH_MAX];

    const char *env_root = getenv("MUJOLAB_PROJECT_ROOT");
    if (env_root == NULL || env_root[0] == '\0') {
        env_root = getenv("ROBOTERA_PROJECT_ROOT");
    }
    const char *home = getenv("HOME");

    /* 1. explicit override */
    if (env_root != NULL && env_root[0] != '\0' && is_project_root(env_root)) {
        char resolved[PATH_MAX];
        snprintf(out, out_size, "%s",
                 realpath(env_root, resolved) ? resolved : env_root);
        return 1;
    }
    /* 2. saved config pointer written by scripts/build_app.py --install */
    if (read_saved_project_root(home, candidate, sizeof(candidate))) {
        snprintf(out, out_size, "%s", candidate);
        return 1;
    }
    /* 3. bundle still inside the project directory: walk up from the bundle
     *    (1..4 levels) instead of assuming one fixed depth. */
    executable_dir(exe_dir, sizeof(exe_dir));
    bundle_dir(exe_dir, bundle, sizeof(bundle));
    if (bundle[0] != '\0') {
        char probe[PATH_MAX];
        snprintf(probe, sizeof(probe), "%s", bundle);
        for (int depth = 0; depth < 4; depth++) {
            char *slash = strrchr(probe, '/');
            if (slash == NULL) {
                break;
            }
            *slash = '\0';
            if (probe[0] == '\0' || is_project_root(probe)) {
                if (probe[0] != '\0') {
                    char resolved[PATH_MAX];
                    snprintf(out, out_size, "%s",
                             realpath(probe, resolved) ? resolved : probe);
                    return 1;
                }
                break;
            }
        }
    }
    /* 4. bundle moved elsewhere: fall back to standard clone locations */
    if (home != NULL && home[0] != '\0') {
        const char *fallbacks[] = {DEFAULT_SUBDIR_PRIMARY, DEFAULT_SUBDIR_LOWER, NULL};
        for (int i = 0; fallbacks[i] != NULL; ++i) {
            snprintf(candidate, sizeof(candidate), "%s/%s", home, fallbacks[i]);
            if (is_project_root(candidate)) {
                snprintf(out, out_size, "%s", candidate);
                return 1;
            }
        }
    }
    return 0;
}

static int ensure_dir_recursive(const char *path) {
    char tmp[PATH_MAX];
    int n = snprintf(tmp, sizeof(tmp), "%s", path);
    if (n <= 0 || (size_t)n >= sizeof(tmp)) {
        return -1;
    }
    while (n > 1 && tmp[n - 1] == '/') {
        tmp[--n] = '\0';
    }
    for (char *p = tmp + 1; *p != '\0'; p++) {
        if (*p == '/') {
            *p = '\0';
            if (mkdir(tmp, 0755) != 0 && errno != EEXIST) {
                return -1;
            }
            *p = '/';
        }
    }
    if (mkdir(tmp, 0755) != 0 && errno != EEXIST) {
        return -1;
    }
    return 0;
}

static void resolve_log_dir(const char *root, char *out, size_t out_size) {
    const char *env_log = getenv("MUJOLAB_LOG_DIR");
    if (env_log != NULL && env_log[0] != '\0') {
        snprintf(out, out_size, "%s", env_log);
        return;
    }
    const char *home = getenv("HOME");
    if (home != NULL && home[0] != '\0') {
        int n = snprintf(out, out_size, "%s/Library/Logs/MujoLab", home);
        if (n > 0 && (size_t)n < out_size && ensure_dir_recursive(out) == 0) {
            return;
        }
    }
    if (root != NULL && root[0] != '\0') {
        snprintf(out, out_size, "%s/logs", root);
    } else {
        snprintf(out, out_size, "/tmp/mujolab-logs");
    }
}

static int open_log_in_dir(const char *logdir) {
    char logpath[PATH_MAX];
    ensure_dir_recursive(logdir);
    int n = snprintf(logpath, sizeof(logpath), "%s/desktop_app.log", logdir);
    if (n <= 0 || (size_t)n >= sizeof(logpath)) {
        return -1;
    }
    return open(logpath, O_WRONLY | O_CREAT | O_APPEND, 0644);
}

static void note(int fd, const char *fmt, const char *a, const char *b) {
    char line[PATH_MAX * 2];
    int n = snprintf(line, sizeof(line), fmt, a, b);
    if (n > 0 && fd >= 0) {
        ssize_t ignored = write(fd, line, (size_t)n);
        (void)ignored;
    }
}

static void note_raw(int fd, const char *text) {
    if (fd >= 0 && text != NULL) {
        ssize_t ignored = write(fd, text, strlen(text));
        (void)ignored;
    }
}

/*: PID recorded by the previous start, or -1 when the file is absent/garbage. */
static pid_t read_pid_at(const char *path) {
    FILE *fp = fopen(path, "r");
    if (fp == NULL) {
        return -1;
    }
    long value = -1;
    if (fscanf(fp, "%ld", &value) != 1) {
        value = -1;
    }
    fclose(fp);
    if (value <= 0 || value > INT_MAX) {
        return -1;
    }
    return (pid_t)value;
}

static int path_is_within(const char *target, const char *base) {
    size_t base_len = strlen(base);
    while (base_len > 1 && base[base_len - 1] == '/') {
        base_len--;
    }
    if (strncmp(target, base, base_len) != 0) {
        return 0;
    }
    return target[base_len] == '\0' || target[base_len] == '/';
}

static int is_under_desktop(const char *path) {
    if (path == NULL || path[0] == '\0') {
        return 0;
    }
    const char *home = getenv("HOME");
    if (home == NULL || home[0] == '\0') {
        return 0;
    }
    char raw_desktop[PATH_MAX];
    int n = snprintf(raw_desktop, sizeof(raw_desktop), "%s/Desktop", home);
    if (n <= 0 || (size_t)n >= sizeof(raw_desktop)) {
        return 0;
    }
    if (path_is_within(path, raw_desktop)) {
        return 1;
    }
    char resolved_home[PATH_MAX];
    char resolved_desktop[PATH_MAX];
    char resolved_path[PATH_MAX];
    const char *target = realpath(path, resolved_path) ? resolved_path : path;
    if (realpath(raw_desktop, resolved_desktop)) {
        if (path_is_within(target, resolved_desktop)) {
            return 1;
        }
    } else if (realpath(home, resolved_home)) {
        int m = snprintf(resolved_desktop, sizeof(resolved_desktop), "%s/Desktop", resolved_home);
        if (m > 0 && (size_t)m < sizeof(resolved_desktop) && path_is_within(target, resolved_desktop)) {
            return 1;
        }
    }
    return 0;
}

static pid_t read_pid_file(const char *logdir, const char *root) {
    char path[PATH_MAX];
    snprintf(path, sizeof(path), "%s/desktop_app.pid", logdir);
    pid_t pid = read_pid_at(path);
    if (pid > 0) {
        return pid;
    }
    /* Read-only fallback for pre-migration instances that wrote <root>/logs/desktop_app.pid.
     * Skip when <root> lives under ~/Desktop so the launcher never touches Desktop/logs/. */
    if (root != NULL && root[0] != '\0' && !is_under_desktop(root)) {
        char legacy_path[PATH_MAX];
        snprintf(legacy_path, sizeof(legacy_path), "%s/logs/desktop_app.pid", root);
        if (strcmp(legacy_path, path) != 0) {
            return read_pid_at(legacy_path);
        }
    }
    return -1;
}

static int pid_is_alive(pid_t pid) {
    if (pid <= 0) {
        return 0;
    }
    if (kill(pid, 0) == 0) {
        return 1;
    }
    return errno == EPERM; /* exists, owned by someone else */
}

static int wait_for_exit(pid_t pid, int timeout_ms) {
    int waited = 0;
    while (waited < timeout_ms) {
        if (!pid_is_alive(pid)) {
            return 1;
        }
        usleep(STALE_POLL_INTERVAL_US);
        waited += STALE_POLL_INTERVAL_US / 1000;
    }
    return !pid_is_alive(pid);
}

/*
 * A previous launch keeps 127.0.0.1:8765 *and* its WKWebView window, so without
 * this the newly built .app would never be the window the user sees (that is
 * exactly how a 14:12 process kept serving the pre-互动仿真台 UI at 15:53).
 * The interpreter writes <log_dir>/desktop_app.pid on every start, so the
 * launcher stops it here before exec'ing the new one.
 */
static void terminate_stale_instance(const char *logdir, const char *root, int fd) {
    pid_t pid = read_pid_file(logdir, root);
    char msg[PATH_MAX];

    if (pid <= 0) {
        note_raw(fd, "[launcher] 无旧进程 PID 记录，直接启动\n");
        return;
    }
    if (pid == getpid()) {
        return;
    }
    if (!pid_is_alive(pid)) {
        snprintf(msg, sizeof(msg), "[launcher] 旧进程 PID %ld 已退出，无需接管\n", (long)pid);
        note_raw(fd, msg);
        return;
    }

    snprintf(msg, sizeof(msg), "[launcher] 发现旧版 desktop_app PID %ld，发送 SIGTERM\n", (long)pid);
    note_raw(fd, msg);
    if (kill(pid, SIGTERM) != 0 && errno != ESRCH) {
        snprintf(msg, sizeof(msg), "[launcher] SIGTERM 失败: %s\n", strerror(errno));
        note_raw(fd, msg);
    }
    if (wait_for_exit(pid, STALE_TERM_TIMEOUT_MS)) {
        note_raw(fd, "[launcher] 旧进程已退出\n");
        return;
    }

    snprintf(msg, sizeof(msg), "[launcher] PID %ld 未在 %d ms 内退出，发送 SIGKILL\n",
             (long)pid, STALE_TERM_TIMEOUT_MS);
    note_raw(fd, msg);
    if (kill(pid, SIGKILL) != 0 && errno != ESRCH) {
        snprintf(msg, sizeof(msg), "[launcher] SIGKILL 失败: %s\n", strerror(errno));
        note_raw(fd, msg);
    }
    if (wait_for_exit(pid, 500)) {
        note_raw(fd, "[launcher] 旧进程已强制退出\n");
    } else {
        note_raw(fd, "[launcher] 警告：旧进程仍存活，端口可能被占用\n");
    }
}

static void forward_signal_handler(int sig) {
    pid_t child = (pid_t)g_child_pid;
    if (child > 0) {
        (void)kill(child, sig);
    }
}

static void install_signal_forwarders(void) {
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = forward_signal_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    (void)sigaction(SIGTERM, &sa, NULL);
    (void)sigaction(SIGINT, &sa, NULL);
    (void)sigaction(SIGHUP, &sa, NULL);
}

/*
 * Spawn the child interpreter with posix_spawn while keeping this signed
 * Mach-O parent alive in waitpid so macOS tccd keeps the bundle's TeamID as
 * the responsible_pid anchor even when Python itself is ad-hoc/conda-signed.
 */
static int spawn_and_supervise(const char *exe, char *const argv[], int fd) {
    sigset_t block_set, old_set;
    sigemptyset(&block_set);
    sigaddset(&block_set, SIGTERM);
    sigaddset(&block_set, SIGINT);
    sigaddset(&block_set, SIGHUP);
    int mask_ok = (sigprocmask(SIG_BLOCK, &block_set, &old_set) == 0);

    posix_spawnattr_t attr;
    int attr_init_rc = posix_spawnattr_init(&attr);
    if (attr_init_rc == 0 && mask_ok) {
        (void)posix_spawnattr_setsigmask(&attr, &old_set);
        (void)posix_spawnattr_setflags(&attr, POSIX_SPAWN_SETSIGMASK);
    }

    pid_t child = -1;
    int rc = posix_spawn(
        &child,
        exe,
        NULL,
        (attr_init_rc == 0) ? &attr : NULL,
        argv,
        environ
    );
    if (attr_init_rc == 0) {
        (void)posix_spawnattr_destroy(&attr);
    }
    if (rc != 0) {
        if (mask_ok) {
            (void)sigprocmask(SIG_SETMASK, &old_set, NULL);
        }
        note(fd, "[launcher] posix_spawn 失败: %s (%s)\n", strerror(rc), exe);
        return 5;
    }

    g_child_pid = (sig_atomic_t)child;
    if (mask_ok) {
        (void)sigprocmask(SIG_SETMASK, &old_set, NULL);
    }

    int status = 0;
    for (;;) {
        pid_t waited = waitpid(child, &status, 0);
        if (waited == child) {
            break;
        }
        if (waited < 0 && errno == EINTR) {
            continue;
        }
        note(fd, "[launcher] waitpid 失败: %s\n", strerror(errno), "");
        g_child_pid = 0;
        return 6;
    }

    g_child_pid = 0;
    if (WIFEXITED(status)) {
        return WEXITSTATUS(status);
    }
    if (WIFSIGNALED(status)) {
        return 128 + WTERMSIG(status);
    }
    return 1;
}

int main(int argc, char *argv[]) {
    (void)argc;
    (void)argv;
    char root[PATH_MAX];
    char logdir[PATH_MAX];
    int fd = -1;

    /* Open launcher log under ~/Library/Logs/MujoLab before touching ~/Desktop. */
    resolve_log_dir(NULL, logdir, sizeof(logdir));
    fd = open_log_in_dir(logdir);
    if (fd >= 0) {
        dup2(fd, STDOUT_FILENO);
        dup2(fd, STDERR_FILENO);
        close(fd);
        fd = STDOUT_FILENO;
    }

    if (!find_project_root(root, sizeof(root))) {
        note_raw(fd, "[launcher] " APP_NAME ": 未找到项目目录 run_sim.py\n");
        return 2;
    }

    note(fd, "[launcher] project root = %s\n", root, "");
    note(fd, "[launcher] log dir = %s\n", logdir, "");

    /* Stop the previous copy before starting this one: it holds port 8765 and
     * its own window, so leaving it alive hides the freshly built frontend. */
    terminate_stale_instance(logdir, root, fd);

    if (chdir(root) != 0) {
        note(fd, "[launcher] 无法进入项目目录 %s: %s\n", root, strerror(errno));
        return 4;
    }

    char python[PATH_MAX];
    snprintf(python, sizeof(python), "%s/.venv/bin/python", root);
    if (!file_exists(python)) {
        note(fd, "[launcher] 缺少虚拟环境解释器 %s，尝试启动首次环境部署向导\n", python, "");
        char bootstrap[PATH_MAX];
        snprintf(bootstrap, sizeof(bootstrap), "%s/scripts/bootstrap.py", root);
        const char *sys_py_candidates[] = {
            "/opt/homebrew/bin/python3.12",
            "/opt/homebrew/bin/python3",
            "/usr/local/bin/python3.12",
            "/usr/local/bin/python3",
            "/usr/bin/python3",
            NULL,
        };
        const char *sys_py = NULL;
        for (int i = 0; sys_py_candidates[i] != NULL; ++i) {
            if (file_exists(sys_py_candidates[i])) {
                sys_py = sys_py_candidates[i];
                break;
            }
        }
        if (sys_py != NULL && file_exists(bootstrap)) {
            char *const setup_argv[] = {
                (char *)sys_py,
                bootstrap,
                "--serve-setup",
                "--open-browser",
                NULL,
            };
            note(fd, "[launcher] starting bootstrap wizard: %s %s\n", sys_py, bootstrap);
            install_signal_forwarders();
            return spawn_and_supervise(sys_py, setup_argv, fd);
        }
        return 3;
    }

    /* A Finder-launched app gets a minimal PATH; include the venv bin, user
     * ~/.local/bin (e.g. agy/uv/colab CLI), ~/.npm-global/bin (global npm CLIs),
     * and standard macOS tool directories. */
    char venv_bin[PATH_MAX];
    snprintf(venv_bin, sizeof(venv_bin), "%s/.venv/bin", root);
    char local_bin[PATH_MAX];
    char npm_global_bin[PATH_MAX];
    const char *home = getenv("HOME");
    if (home != NULL && home[0] != '\0') {
        snprintf(local_bin, sizeof(local_bin), "%s/.local/bin", home);
        snprintf(npm_global_bin, sizeof(npm_global_bin), "%s/.npm-global/bin", home);
    } else {
        local_bin[0] = '\0';
        npm_global_bin[0] = '\0';
    }
    const char *old_path = getenv("PATH");
    size_t path_len = strlen(venv_bin) + strlen(local_bin) + strlen(npm_global_bin) +
                      (old_path ? strlen(old_path) : 0) + 128;
    char *new_path = (char *)malloc(path_len);
    if (new_path != NULL) {
        if (local_bin[0] != '\0' && npm_global_bin[0] != '\0') {
            snprintf(new_path, path_len,
                     "%s:%s:%s:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin:%s",
                     venv_bin, local_bin, npm_global_bin, old_path ? old_path : "");
        } else {
            snprintf(new_path, path_len,
                     "%s:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin:%s",
                     venv_bin, old_path ? old_path : "");
        }
        setenv("PATH", new_path, 1);
        free(new_path);
    }
    setenv("PYTHONUNBUFFERED", "1", 1);
    setenv("MUJOLAB_LOG_DIR", logdir, 1);
    if (home != NULL && home[0] != '\0') {
        char mpl_dir[PATH_MAX];
        int mn = snprintf(mpl_dir, sizeof(mpl_dir), "%s/Library/Caches/MujoLab/matplotlib", home);
        if (mn > 0 && (size_t)mn < sizeof(mpl_dir) && ensure_dir_recursive(mpl_dir) == 0) {
            setenv("MPLCONFIGDIR", mpl_dir, 1);
        } else {
            setenv("MPLCONFIGDIR", "/tmp/mujolab-matplotlib", 1);
        }
    } else {
        setenv("MPLCONFIGDIR", "/tmp/mujolab-matplotlib", 1);
    }
    setenv("MUJOLAB_PROJECT_ROOT", root, 1);
    if (getenv("PYTHONHOME") != NULL) {
        unsetenv("PYTHONHOME"); /* a foreign PYTHONHOME breaks the venv interpreter */
    }

    char *const child_argv[] = {python, "-m", "app.desktop_app", NULL};
    /* Written before spawn so a hang inside the interpreter still leaves a
     * trace: the last line in the log is the intent, not a missing start. */
    note(fd, "[launcher] starting %s -m app.desktop_app (log dir: %s)\n", python, logdir);
    install_signal_forwarders();
    return spawn_and_supervise(python, child_argv, fd);
}
