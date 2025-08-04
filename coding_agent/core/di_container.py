"""依存性注入コンテナ

Agnoフレームワークベースのコーディングエージェント用の軽量なDIコンテナを提供します。
"""

import inspect
from collections.abc import Callable
from functools import wraps
from typing import Any, TypeVar, get_type_hints

from loguru import logger

T = TypeVar('T')


class DIContainer:
    """軽量な依存性注入コンテナ"""

    def __init__(self) -> None:
        """DIコンテナを初期化します.

        サービス、ファクトリー、シングルトンの辞書を初期化します。
        """
        self._services: dict[type[Any], Any] = {}
        self._factories: dict[type[Any], Callable[[], Any]] = {}
        self._singletons: dict[type[Any], Any] = {}

    def register_singleton(self, interface: type[T], implementation: T) -> None:
        """シングルトンインスタンスを登録"""
        self._singletons[interface] = implementation
        logger.debug(f"Registered singleton: {interface.__name__} -> {implementation.__class__.__name__}")

    def register_factory(self, interface: type[T], factory: Callable[[], T]) -> None:
        """ファクトリ関数を登録"""
        self._factories[interface] = factory
        logger.debug(f"Registered factory: {interface.__name__} -> {factory.__name__}")

    def register_service(self, interface: type[T], implementation: type[T]) -> None:
        """サービスクラスを登録"""
        self._services[interface] = implementation
        logger.debug(f"Registered service: {interface.__name__} -> {implementation.__name__}")

    def get(self, interface: type[T]) -> T:
        """依存関係を解決してインスタンスを取得"""
        # シングルトンをチェック
        if interface in self._singletons:
            return self._singletons[interface]

        # ファクトリをチェック
        if interface in self._factories:
            instance = self._factories[interface]()
            # ファクトリで作成されたインスタンスの依存関係も解決
            self._inject_dependencies(instance)
            return instance

        # サービスをチェック
        if interface in self._services:
            service_class = self._services[interface]
            instance = self._create_instance(service_class)
            return instance

        # 直接クラスから作成を試行
        try:
            instance = self._create_instance(interface)
            return instance
        except Exception as e:
            raise ValueError(f"Cannot resolve dependency: {interface.__name__}. Error: {e}")

    def _create_instance(self, cls: type[T]) -> T:
        """クラスのインスタンスを作成し、依存関係を注入"""
        # コンストラクタの引数を取得
        sig = inspect.signature(cls.__init__)
        params = {}

        for param_name, param in sig.parameters.items():
            if param_name == 'self':
                continue

            # 型ヒントを取得
            if param.annotation != inspect.Parameter.empty:
                try:
                    dependency = self.get(param.annotation)
                    params[param_name] = dependency
                except ValueError:
                    if param.default != inspect.Parameter.empty:
                        # デフォルト値がある場合はスキップ
                        continue
                    raise

        # インスタンスを作成
        instance = cls(**params)

        # フィールドレベルの依存関係注入
        self._inject_dependencies(instance)

        return instance

    def _inject_dependencies(self, instance: Any) -> None:
        """インスタンスのフィールドに依存関係を注入"""
        # 型ヒントを取得
        type_hints = get_type_hints(instance.__class__)

        for field_name, field_type in type_hints.items():
            if hasattr(instance, f'_{field_name}') and getattr(instance, f'_{field_name}') is None:
                try:
                    dependency = self.get(field_type)
                    setattr(instance, f'_{field_name}', dependency)
                    logger.debug(f"Injected {field_type.__name__} into {instance.__class__.__name__}.{field_name}")
                except ValueError:
                    # 依存関係が解決できない場合はスキップ
                    pass


# グローバルコンテナ
_container = DIContainer()


def get_container() -> DIContainer:
    """グローバルDIコンテナを取得"""
    return _container


def injectable(cls: type[T]) -> type[T]:
    """クラスを注入可能にマークするデコレータ"""
    # 元のinitメソッドを保存
    original_init = cls.__init__

    @wraps(original_init)
    def new_init(self, *args, **kwargs) -> None:
        # 元のinitを呼び出し
        original_init(self, *args, **kwargs)

        # 依存関係を注入
        _container._inject_dependencies(self)

    cls.__init__ = new_init
    return cls


def inject(func: Callable) -> Callable:
    """関数の引数に依存関係を注入するデコレータ"""

    @wraps(func)
    def wrapper(*args, **kwargs):
        sig = inspect.signature(func)

        # 型ヒントベースで引数を解決
        for param_name, param in sig.parameters.items():
            if param_name not in kwargs and param.annotation != inspect.Parameter.empty:
                try:
                    dependency = _container.get(param.annotation)
                    kwargs[param_name] = dependency
                except ValueError:
                    if param.default == inspect.Parameter.empty:
                        raise

        return func(*args, **kwargs)

    return wrapper


# 便利な設定関数
def configure_model_provider(provider_class: type, **config) -> None:
    """モデルプロバイダーを設定"""
    from ..providers.model_provider import ModelProvider

    def factory():
        return provider_class(**config)

    _container.register_factory(ModelProvider, factory)


def configure_search_provider(provider_class: type, **config) -> None:
    """検索プロバイダーを設定"""
    from ..providers.search_provider import SearchProvider

    def factory():
        return provider_class(**config)

    _container.register_factory(SearchProvider, factory)


def configure_storage_provider(provider_class: type, **config) -> None:
    """ストレージプロバイダーを設定"""
    from ..providers.storage_provider import StorageProvider

    def factory():
        return provider_class(**config)

    _container.register_factory(StorageProvider, factory)
