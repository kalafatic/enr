package ai.enr.manager.models.enr;

import ai.enr.manager.models.ModelProvider;
import ai.enr.manager.models.ModelProviderConfig;
import ai.enr.manager.models.ModelProviderContext;
import ai.enr.manager.models.ModelProviderFactory;

/**
 * Service-loader factory for the ENR native model provider. Registered through
 * {@code META-INF/services/ai.enr.manager.models.ModelProviderFactory}; enabled
 * by default unless {@code model_providers.enr.enabled: false}.
 */
public final class EnrModelProviderFactory implements ModelProviderFactory {

    @Override
    public String id() {
        return EnrModelProvider.PROVIDER_TYPE;
    }

    @Override
    public ModelProvider create(ModelProviderConfig config) {
        return new EnrModelProvider(config);
    }

    @Override
    public ModelProvider create(ModelProviderConfig config, ModelProviderContext context) {
        return new EnrModelProvider(config, context);
    }
}
