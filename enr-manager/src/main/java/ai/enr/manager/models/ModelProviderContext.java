package ai.enr.manager.models;

import ai.enr.manager.EnrConfig;
import ai.enr.manager.catalog.Catalogs;
import ai.enr.manager.download.DownloadManager;
import ai.enr.manager.download.ModelArtifactResolver;
import ai.enr.manager.download.ShardedModelDownloader;
import ai.enr.manager.logs.LogBuffer;
import ai.enr.manager.store.ModelStore;

import java.util.function.Consumer;

/**
 * Runtime dependencies passed to context-aware {@link ModelProviderFactory}
 * implementations. The Ollama provider requires none of these; the ENR native
 * provider uses ENR's own resolver, downloader and model store only.
 */
public record ModelProviderContext(
        EnrConfig config,
        ModelStore store,
        Catalogs catalogs,
        DownloadManager downloads,
        ShardedModelDownloader acquisition,
        ModelArtifactResolver resolver,
        LogBuffer log,
        Consumer<String> unloader) {
}
